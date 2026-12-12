#!/usr/bin/env python3
"""Paired counterfactuals on recorded observations. No environment step or retraining."""
import argparse
import copy
import gc
import hashlib
import importlib.metadata
import json
from pathlib import Path

from model_policy import ModelPolicy

ROLES=('MINER','BUILDER','CRAFTER')


def load_states(path, role, seed, instruction, from_step, limit):
    size=path.stat().st_size; rows=[]; i=ROLES.index(role)
    with path.open('rb') as f:
        while f.tell()<size:
            raw=f.readline(size-f.tell())
            if not raw or not raw.endswith(b'\n'): break
            row=json.loads(raw)
            if row['seed']!=seed or (instruction is not None and row['instruction_idx']!=instruction) or row['step']<from_step: continue
            view=row['views'][i]
            if view['role']!=role: raise ValueError('Role order differs')
            obs=json.loads(view['messages'][1]['content'])
            if not isinstance(obs['selected_action_history'],list): raise ValueError('History is not a list')
            rows.append({'seed':seed,'instruction_idx':row['instruction_idx'],'step':row['step'],
                         'view':view,'recorded':row['answers'][i], 'history':obs['selected_action_history']})
    ids={r['instruction_idx'] for r in rows}
    if len(ids)>1:raise ValueError('Seed matches multiple instructions; specify --instruction-idx')
    if not rows:raise ValueError('No matching recorded states')
    # Even spacing across the eligible trajectory, including both endpoints.
    if len(rows)>limit:
        indices=[round(k*(len(rows)-1)/(limit-1)) for k in range(limit)] if limit>1 else [0]
        rows=[rows[i] for i in indices]
    return rows,size


def without_history(view):
    messages=copy.deepcopy(view['messages'])
    obs=json.loads(messages[1]['content'])
    obs['selected_action_history']=[]
    messages[1]['content']=json.dumps(obs,ensure_ascii=False,separators=(',',':'))
    return messages


def inference(policy, role, rows):
    result=[]
    for row in rows:
        view=row['view']
        orig=policy.act(role,view['messages'],view['allowed_actions'])
        empty=policy.act(role,without_history(view),view['allowed_actions'])
        result.append({'step':row['step'],'history':row['history'], 'recorded':row['recorded'],
                       'original_history':orig, 'empty_history':empty})
        print(json.dumps({'step':row['step'],'original':orig['action'],'empty':empty['action'], 'recorded':row['recorded']['action']}),flush=True)
    return result


def action_key(answer):return answer['action'],answer.get('error')


def summarize(current, matched):
    n=len(current)
    return {'states':n,
            'baseline_action_mismatches':sum(action_key(a['recorded'])!=action_key(a['original_history']) for a in current),
            'history_changed_action_baseline':sum(action_key(a['original_history'])!=action_key(a['empty_history']) for a in current),
            'quantization_changed_action_original_history':sum(action_key(a['original_history'])!=action_key(b['original_history']) for a,b in zip(current,matched)),
            'history_changed_action_double_quant':sum(action_key(b['original_history'])!=action_key(b['empty_history']) for b in matched),
            'note':'These are paired decision changes on recorded states, not accuracy or SR; changing history or precision may be out-of-distribution.'}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--steps',type=Path,required=True)
    p.add_argument('--role',choices=ROLES,required=True)
    p.add_argument('--adapter',type=Path,required=True)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--instruction-idx',type=int)
    p.add_argument('--from-step',type=int,default=5)
    p.add_argument('--max-states',type=int,default=12)
    p.add_argument('--device',choices=['auto','cuda'],default='cuda')
    p.add_argument('--baseline-commit',help='Optional baseline Hub commit SHA (not independently verified)')
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if args.max_states<1 or args.from_step<0:raise ValueError('Invalid sample selection')
    if args.output.exists():raise ValueError('Output must be new')
    rows,size=load_states(args.steps,args.role,args.seed,args.instruction_idx,args.from_step,args.max_states)
    print(f'Loaded {len(rows)} recorded states; first run reproduces existing rollout, then uses double quantization.',flush=True)
    kwargs={'device':args.device,'quantize':True,'max_length':2048,'max_new_tokens':32}
    all_results=[]
    for double in (False,True):
        print(f'Loading model: double_quant={double}',flush=True)
        policy=ModelPolicy({args.role:args.adapter},double_quant=double,**kwargs)
        try:
            if policy.contracts[args.role]['config'].get('sequence_context_turns',0):
                raise ValueError('This ablation requires a single-state adapter; sequence inputs need their own context')
            all_results.append(inference(policy,args.role,rows))
        finally:
            del policy
            gc.collect()
            import torch
            if torch.cuda.is_available():torch.cuda.empty_cache()
    current,matched=all_results
    adapter_file=args.adapter/'adapter_model.safetensors'
    digest=hashlib.sha256()
    with adapter_file.open('rb') as f:
        for block in iter(lambda: f.read(8*1024*1024),b''):digest.update(block)
    versions={name:importlib.metadata.version(name) for name in ('torch','transformers','peft','bitsandbytes')}
    result={'config':{'source_steps':str(args.steps),'snapshot_bytes':size,'role':args.role,'adapter':str(args.adapter),
                      'baseline_hf_commit_unverified':args.baseline_commit, 'adapter_sha256':digest.hexdigest(), 'versions':versions,
                      'seed':args.seed,'instruction_idx':rows[0]['instruction_idx'],'from_step':args.from_step,
                      'sample_steps':[r['step'] for r in rows], 'generation':'greedy; NF4; original evaluator settings'},
            'summary':summarize(current,matched),
            'baseline_no_double_quant':current,'double_quant_like_training':matched}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x') as f:json.dump(result,f,ensure_ascii=False,indent=2)
    print(json.dumps(result['summary'],indent=2),flush=True)
    print('Report:',args.output,flush=True)


if __name__=='__main__':main()
