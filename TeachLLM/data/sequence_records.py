"""Validation and indexing for mappo_sequence_v1, preserving episode splits."""
from collections import Counter
import hashlib
import json
from pathlib import Path
from sft_records import Entry, SPLITS, VIEW_KEYS, parse_action, validate_record


def scan_sequences(root, role, context_turns):
    root=Path(root).resolve()
    if (root/'INCOMPLETE').exists(): raise ValueError('Sequence export incomplete')
    report=json.loads((root/'sequence_report.json').read_text())
    if (report['role']!=role or report['format_version']!='mappo_sequence_v1'
        or report['context_turns']!=context_turns): raise ValueError('Sequence contract mismatch')
    entries={s:[] for s in SPLITS};seen=set();episodes={};files=[];actions=Counter();counts=Counter();system=None
    for split in SPLITS:
        path=root/'roles'/role.lower()/(split+'.jsonl');digest=hashlib.sha256();n=0
        with path.open('rb') as f:
            while True:
                offset=f.tell();raw=f.readline()
                if not raw:break
                digest.update(raw)
                if not raw.strip():continue
                n+=1
                try:
                    row=json.loads(raw);m=row['metadata'];msgs=row['messages'];steps=m['sequence_context_steps'];source=m['sequence_source']
                    if m['sequence_format']!='mappo_sequence_v1' or not isinstance(source,str) or len(steps)>context_turns:
                        raise ValueError('Invalid sequence metadata')
                    if len(msgs)!=3+2*len(steps) or [x['role'] for x in msgs]!=['system']+['user','assistant']*(len(steps)+1):
                        raise ValueError('Invalid turn order')
                    target=m['step_id']
                    if steps != list(range(target-len(steps),target)):raise ValueError('Noncontiguous or future context')
                    final={'messages':[msgs[0],msgs[-2],msgs[-1]],'metadata':m}
                    view,label=validate_record(final,role)
                    for i in range(len(steps)):
                        prev=json.loads(msgs[1+i*2]['content']); act=parse_action(msgs[2+i*2]['content'])
                        if set(prev)!=VIEW_KEYS or prev['role']!=role or prev['id']!=view['id'] or prev['goal']!=view['goal']:
                            raise ValueError('Previous view violates role/goal contract')
                        if act is None or act not in prev['allowed_actions']:raise ValueError('Invalid previous action')
                    prompt=msgs[0]['content']
                    if system is None:system=prompt
                    if prompt!=system or prompt!=report['system_prompt']:raise ValueError('System prompt differs')
                    episode=(source,m['trajectory_id']); description=(split,m['task_name'],view['goal'])
                    if episode in episodes and episodes[episode]!=description:raise ValueError('Episode crosses split or goal')
                    episodes[episode]=description
                    k=(*episode,target)
                    if k in seen:raise ValueError('Duplicate target step')
                    seen.add(k);entries[split].append(Entry(path,offset,source,m['task_name']))
                    actions[f'{split}/{label}']+=1;counts[f'{source}/{split}']+=1
                except (KeyError,TypeError,ValueError,IndexError) as exc:raise ValueError(f'{path}:{n}: {exc}') from exc
        if digest.hexdigest()!=report['files_sha256'][split]:raise ValueError(f'Sequence checksum mismatch: {path}')
        files.append({'source':'sequence','split':split,'path':str(path),'rows':n,'sha256':digest.hexdigest()})
    return entries,{'role':role,'files':files,'rows':dict(counts),'ineffective':{},
                    'retained':{s:len(entries[s]) for s in SPLITS},'actions':dict(actions),'episodes':len(episodes),
                    'system_prompt':system,'sequence_context_turns':context_turns,
                    'world_seed_coverage_note':'Source dataset does not establish world-level disjointness.'}
