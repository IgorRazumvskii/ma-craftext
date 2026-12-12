#!/usr/bin/env python3
"""Build paired-observation SFT windows on the same anchors as an existing run.

The input is the audited role JSONL used for baseline. Past turns are drawn
only from the same source, episode and split, and only while step IDs are
strictly adjacent. An unavailable prior step ends the context immediately.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from sft_records import ROLES, read_entry, resolve_files, scan_role, select_entries


def key(source, row):
    m=row['metadata']
    return source, m['trajectory_id'], m['step_id']


def build(data, baseline, output, role, context_turns):
    if not 1 <= context_turns <= 2: raise ValueError('context turns must be 1 or 2')
    if output.exists(): raise ValueError('Sequence output directory must be new')
    contract=json.loads((baseline/'run_config.json').read_text());cfg=contract['config']
    if cfg['role'] != role: raise ValueError('Baseline role differs')
    entries,audit=scan_role([data],role,drop_ineffective=not cfg['keep_ineffective'])
    original={(f['source'],f['split']): f['sha256'] for f in contract['files']}
    current={(f['source'],f['split']): f['sha256'] for f in audit['files']}
    if current != original: raise ValueError('Dataset files differ from original training hashes')
    chosen={'train':select_entries(entries['train'],cfg['max_train'],cfg['seed'],cfg['balance_tasks']),
            'validation':select_entries(entries['validation'],cfg['max_validation'],cfg['seed']+1)}
    if not all(chosen.values()):raise ValueError('Empty selected train or validation')
    refs={}; needed=set(); count_by_task=Counter();count_by_source=Counter()
    for split,subset in chosen.items():
        refs[split]=[]
        for entry in subset:
            row=read_entry(entry);m=row['metadata'];k=key(entry.source,row)
            refs[split].append((k,row))
            if split=='train':count_by_task[m['task_name']]+=1;count_by_source[m.get('source','unspecified')]+=1
            for i in range(1,context_turns+1):
                if m['step_id']>=i:needed.add((split,entry.source,m['trajectory_id'],m['step_id']-i))
    expected=contract['selected']
    if dict(count_by_task)!=expected['train_by_task'] or dict(count_by_source)!=expected['train_by_record_source']:
        raise ValueError('Baseline selected subset summary differs')
    print('Anchors selected and baseline verified; collecting prior steps',flush=True)
    prior={}
    for source,split,path in resolve_files([data],role):
        if split not in chosen:continue
        digest=hashlib.sha256()
        with path.open('rb') as f:
            for raw in f:
                digest.update(raw)
                if not raw.strip():continue
                row=json.loads(raw);m=row['metadata'];k=(split,source,m['trajectory_id'],m['step_id'])
                if k in needed:
                    if k in prior:raise ValueError(f'Duplicate prior step {k}')
                    prior[k]=row
        if digest.hexdigest()!=current[(source,split)]:raise ValueError('Input changed during preparation')
        print('Read context:',role,split,flush=True)
    output.mkdir(parents=True,exist_ok=False)
    marker=output/'INCOMPLETE';marker.write_text('Sequence export in progress.\n')
    dest=output/'roles'/role.lower();dest.mkdir(parents=True)
    summary={};out_hashes={};cow_summary={}
    for split in ('train','validation','test'):
        counts=Counter();cow=Counter();digest=hashlib.sha256()
        with (dest/(split+'.jsonl')).open('xb') as f:
            for (source,tid,step),row in refs.get(split,[]):
                found=[]
                for dist in range(1,context_turns+1):
                    previous=prior.get((split,source,tid,step-dist))
                    if previous is None:break
                    if previous['metadata']['role']!=role or previous['metadata']['task_name']!=row['metadata']['task_name']:
                        raise ValueError('Prior record identity mismatch')
                    if json.loads(previous['messages'][1]['content'])['goal'] != json.loads(row['messages'][1]['content'])['goal']:
                        raise ValueError('Goal changed within episode')
                    found.append(previous)
                found.reverse()
                messages=[row['messages'][0]]
                for item in found: messages.extend(item['messages'][1:])
                messages.extend(row['messages'][1:])
                meta=dict(row['metadata']);meta['sequence_format']='mappo_sequence_v1'
                meta['sequence_context_steps']=[v['metadata']['step_id'] for v in found]
                meta['sequence_source']=source
                record={'messages':messages,'metadata':meta}
                if role=='CRAFTER' and meta['task_name']=='EAT_COW':
                    cow['anchors']+=1
                    view=json.loads(row['messages'][1]['content'])
                    if any(e.get('type')=='cow' for e in view['observation']['visible_entities']):cow['cow_visible']+=1
                    if row['messages'][2]['content']=='<action>DO</action>':cow['target_do']+=1
                    cow[f'context_{len(found)}']+=1
                raw=(json.dumps(record,ensure_ascii=False,separators=(',',':'))+'\n').encode()
                f.write(raw);digest.update(raw);counts[len(found)]+=1
        summary[split]={str(i):counts[i] for i in range(context_turns+1)}
        out_hashes[split]=digest.hexdigest();cow_summary[split]=dict(cow)
    report={'role':role,'format_version':'mappo_sequence_v1','context_turns':context_turns,
            'counts_by_context_turns':summary,'eat_cow_anchor_coverage':cow_summary,'files_sha256':out_hashes,'input_files':audit['files'],
            'baseline_config':cfg,'train_by_task':dict(count_by_task),'train_by_record_source':dict(count_by_source),
            'system_prompt':audit['system_prompt'],
            'note':'Past turns are contiguous recorded steps from the same source, episode and split; labels are the final actions only. Test split intentionally empty.'}
    (output/'sequence_report.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
    marker.unlink()
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--baseline',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--role',choices=ROLES,default='CRAFTER')
    p.add_argument('--context-turns',type=int,default=2)
    a=p.parse_args()
    result=build(a.data,a.baseline,a.output,a.role,a.context_turns)
    print(json.dumps({k:v for k,v in result.items() if k not in ('input_files','system_prompt','baseline_config')},indent=2))

if __name__=='__main__':main()
