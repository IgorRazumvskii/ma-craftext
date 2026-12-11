#!/usr/bin/env python3
"""CPU-only audit: compare recorded rollout loops with the actual SFT train subset.

Reads a stable snapshot of an actively written steps.jsonl and reproduces the
selected training subset from the saved training contract. It does not generate
new actions, retrain models, or modify any dataset or rollout files.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'data'))
from sft_records import read_entry, scan_role, select_entries

ROLES = ('MINER', 'BUILDER', 'CRAFTER')


def observe(stats, view, action):
    hist = view['selected_action_history']
    stats['total'] += 1
    stats['actions'][action] += 1
    if hist and hist[-1] == action: stats['repeat_previous'] += 1
    if len(hist) == 5 and len(set(hist)) == 1:
        stats['history_all_same'] += 1
        if hist[-1] == action: stats['after_5_same_repeat'] += 1


def fresh():
    return {'total':0, 'repeat_previous':0, 'history_all_same':0, 'after_5_same_repeat':0, 'actions':Counter()}


def result(stats):
    n, h = stats['total'], stats['history_all_same']
    return {**stats, 'actions': dict(stats['actions']),
            'repeat_previous_rate': stats['repeat_previous']/n if n else None,
            'repeat_after_5_same_rate': stats['after_5_same_repeat']/h if h else None}


def audit_rollout(path, target_tasks):
    counts = defaultdict(fresh); histories = {}; mismatches = []; steps = Counter(); done = {}
    max_read = path.stat().st_size
    with path.open('rb') as f:
        while f.tell() < max_read:
            raw = f.readline(max_read - f.tell())
            if not raw: break
            if not raw.endswith(b'\n'): break  # concurrent writer's incomplete last line
            row=json.loads(raw); key=(row['instruction_idx'], row['seed'])
            expected=histories.setdefault(key,[[] for _ in ROLES])
            if row['step'] != steps[key]: raise ValueError(f'Non-contiguous steps for episode {key}')
            steps[key] += 1; done[key]={'done':row['done'], 'success':row['success']}
            for i,role in enumerate(ROLES):
                view_data=row['views'][i]
                if view_data['role'] != role: raise ValueError(f'Unexpected role in {key}, step {row["step"]}')
                view=json.loads(view_data['messages'][1]['content'])
                action=row['answers'][i]['action']
                if view['selected_action_history'] != expected[i][-5:]:
                    mismatches.append({'episode':key,'step':row['step'],'role':role})
                expected[i].append(action)
                observe(counts[(key,role)],view,action)
    episodes=[]
    for key in sorted(steps,key=lambda x:x[1]):
        episodes.append({'instruction_idx':key[0],'seed':key[1], 'steps':steps[key],**done[key],
                         'roles':{role:result(counts[(key,role)]) for role in ROLES}})
    return {'snapshot_bytes':max_read,'episodes':episodes,'history_mismatches':mismatches,
            'note':'A live rollout may include an incomplete episode; done=false is not a failure until it finishes.'}


def audit_train(data, run, role, tasks):
    contract=json.loads((run/'run_config.json').read_text());cfg=contract['config']
    if cfg['role']!=role: raise ValueError('Role and training contract differ')
    code_mismatch=[]
    for path,expected in contract.get('code_sha256',{}).items():
        actual=hashlib.sha256((ROOT/path).read_bytes()).hexdigest()
        if actual!=expected: code_mismatch.append(path)
    entries,audit=scan_role([data],role,drop_ineffective=not cfg['keep_ineffective'])
    original={(f['source'],f['split']):f for f in contract['files']}
    files_match=all((f['source'],f['split']) in original and f['sha256']==original[(f['source'],f['split'])]['sha256'] for f in audit['files']) and len(audit['files'])==len(original)
    selected=select_entries(entries['train'],cfg['max_train'],cfg['seed'],cfg['balance_tasks'])
    total=fresh(); by_task=defaultdict(fresh); sources=Counter(); task_counts=Counter(); episodes=set()
    for entry in selected:
        row=read_entry(entry);view=json.loads(row['messages'][1]['content']); label=row['messages'][2]['content']
        action=label[len('<action>'):-len('</action>')]
        meta=row['metadata'];sources[meta.get('source','unspecified')]+=1; task_counts[meta['task_name']]+=1
        episodes.add((entry.source,meta['trajectory_id']))
        observe(total,view,action)
        if not tasks or meta['task_name'] in tasks:observe(by_task[meta['task_name']],view,action)
    expected=contract.get('selected',{})
    expected_sources=expected.get('train_by_record_source')
    selection_matches=(dict(task_counts)==expected.get('train_by_task') and (expected_sources is None or dict(sources)==expected_sources))
    return {'role':role,'selected':len(selected),'distinct_episodes':len(episodes),
            'data_hashes_match_training':files_match,'selection_summary_matches_training':selection_matches,
            'current_code_hash_mismatch':code_mismatch,'sources':dict(sources),'overall':result(total),
            'tasks':{task:result(by_task[task]) for task in sorted(tasks or by_task)},
            'note':'Repeat rates are descriptive, not evidence that history caused the action.'}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--steps',type=Path,required=True)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--run',type=Path,required=True,help='Training output directory containing run_config.json')
    p.add_argument('--role',choices=ROLES,required=True)
    p.add_argument('--tasks',nargs='*',default=['EAT_COW','COLLECT_STONE','PLACE_PLANT','MAKE_IRON_PICKAXE','MAKE_IRON_SWORD'])
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if args.output.exists():raise ValueError('Output file must be new')
    print('Reading rollout snapshot...',flush=True)
    rollout=audit_rollout(args.steps,args.tasks)
    print(f'Found {len(rollout["episodes"])} episodes; scanning full dataset for {args.role}...',flush=True)
    training=audit_train(args.data,args.run,args.role,set(args.tasks))
    out={'rollout':rollout,'training':training}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x') as f:json.dump(out,f,indent=2)
    print(json.dumps({'rollout_episodes':len(rollout['episodes']), 'history_mismatches':len(rollout['history_mismatches']),
                      'training':training, 'report':str(args.output)},indent=2))


if __name__=='__main__':main()
