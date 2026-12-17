#!/usr/bin/env python3
"""Build baseline-matched SFT experiment with skill substitutions within task/source."""
import argparse,collections,hashlib,json,pathlib,random,sys
from sft_records import scan_role,select_entries,read_entry,validate_record,ineffective_reason
ROLES=('MINER','BUILDER','CRAFTER')
def identity(row):
 m=row['metadata'];return (m['source'],m['trajectory_id'],m['step_id'])
def stratum(row):
 m=row['metadata'];return (m['source'],m['task_name'])
def counts(rows):return collections.Counter(stratum(r) for r in rows)
def swap(base,candidates,limit,seed):
 rng=random.Random(seed); out=list(base);keys={identity(x) for x in out}
 if len(keys)!=len(out):raise ValueError('duplicate baseline examples')
 baseline_keys=frozenset(keys)
 by_group=collections.defaultdict(list)
 for i,row in enumerate(out):by_group[stratum(row)].append(i)
 for group in by_group.values():rng.shuffle(group)
 candidates=list(candidates); rng.shuffle(candidates); used=set();per_skill=collections.Counter(); replaced=0
 # Round-robin across skills so abundant categories cannot consume the whole budget.
 pools=collections.defaultdict(list)
 for row,skill in candidates:pools[skill].append(row)
 skills=sorted(pools);rng.shuffle(skills)
 while skills and replaced<limit:
  remaining=[]
  for skill in skills:
   pool=pools[skill];done=False
   while pool:
    row=pool.pop(); k=identity(row);g=stratum(row)
    if k in keys or k in baseline_keys:continue
    slots=by_group.get(g,[])
    while slots and slots[-1] in used:slots.pop()
    if not slots:continue
    idx=slots.pop();used.add(idx);keys.remove(identity(out[idx]));out[idx]=row;keys.add(k);replaced+=1;per_skill[skill]+=1;done=True;break
   if pool:remaining.append(skill)
   if replaced>=limit:break
  skills=remaining
 if counts(out)!=counts(base):raise ValueError('stratum counts changed')
 return out,dict(per_skill),replaced

def main():
 p=argparse.ArgumentParser();p.add_argument('--data',type=pathlib.Path,required=True);p.add_argument('--skills',type=pathlib.Path,required=True);p.add_argument('--runs',type=pathlib.Path,required=True);p.add_argument('--output',type=pathlib.Path,required=True);p.add_argument('--replace',type=int,default=1200);p.add_argument('--seed',type=int,default=42);a=p.parse_args()
 if a.replace<0 or a.output.exists():raise ValueError('invalid limit or output exists')
 if (a.skills/'INCOMPLETE').exists():raise ValueError('Skill export incomplete')
 sr=json.loads((a.skills/'report.json').read_text());a.output.mkdir(parents=True);(a.output/'INCOMPLETE').write_text('build in progress\n');report={'version':'controlled_skill_mix_v1','seed':a.seed,'requested_replacements_per_role':a.replace,'roles':{},'warning':'Validation is baseline selected examples. Test is intentionally empty; evaluate on original held-out split and environment.'}
 for role in ROLES:
  run=a.runs/('MINER-retry' if role=='MINER' else role); contract=json.loads((run/'run_config.json').read_text());cfg=contract['config']
  if cfg['role']!=role or cfg['max_train']!=30000 or cfg['max_validation']!=500 or not cfg['balance_tasks']:raise ValueError('unexpected baseline config')
  entries,audit=scan_role([a.data],role,drop_ineffective=not cfg['keep_ineffective']);expected={(x['source'],x['split']):x['sha256'] for x in contract['files']};actual={(x['source'],x['split']):x['sha256'] for x in audit['files']}
  if expected!=actual:raise ValueError('source hashes differ from baseline')
  for split in ('train','validation'):
   skillhash=sr['splits'][split]['input_prefixes'][role]
   if not skillhash['complete_file_hash'] or skillhash['sha256']!=actual[('0:0',split)]:raise ValueError('skill provenance does not match input')
  base=[read_entry(e) for e in select_entries(entries['train'],cfg['max_train'],cfg['seed'],cfg['balance_tasks'])];val=[read_entry(e) for e in select_entries(entries['validation'],cfg['max_validation'],cfg['seed']+1)]
  expected_summary=contract['selected'];task_counts=collections.Counter(r['metadata']['task_name'] for r in base);source_counts=collections.Counter(r['metadata']['source'] for r in base)
  if dict(task_counts)!=expected_summary['train_by_task'] or dict(source_counts)!=expected_summary['train_by_record_source']:raise ValueError('baseline selection summary mismatch')
  f=a.skills/'roles'/role.lower()/'train.jsonl';g=a.skills/(role.lower()+'-train-audit.jsonl');cs=[]
  with f.open() as inp,g.open() as ann:
   for line,al in zip(inp,ann,strict=True):
    row=json.loads(line);info=json.loads(al);m=row['metadata']
    if (m['source'],m['trajectory_id'],m['step_id'],m['role'])!=(info['source'],info['trajectory_id'],info['step_id'],info['role']):raise ValueError('annotation does not match row')
    view,label=validate_record(row,role)
    if ineffective_reason(view,label) and not cfg['keep_ineffective']:continue
    if info['skill']!='background':cs.append((row,info['skill']))
  mixed,per_skill,n=swap(base,cs,a.replace,a.seed)
  target=a.output/'roles'/role.lower();target.mkdir(parents=True);files={}
  for split,rows in [('train',mixed),('validation',val),('test',[])]:
   digest=hashlib.sha256();path=target/(split+'.jsonl')
   with path.open('xb') as f:
    for row in rows:
     raw=(json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\n').encode();f.write(raw);digest.update(raw)
   files[split]={'rows':len(rows),'sha256':digest.hexdigest()}
  report['roles'][role]={'replaced':n,'by_skill':per_skill,'files':files,'original_train_by_task':dict(task_counts),'original_train_by_source':dict(source_counts),'baseline_run':str(run),'baseline_input_sha256':{k[1]:v for k,v in actual.items()},'validation_same_rows_and_order_as_baseline':True}
  print(role,'replacements',n,'by_skill',per_skill,flush=True)
 (a.output/'report.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n');(a.output/'INCOMPLETE').unlink();print('Ready:',a.output,flush=True)
if __name__=='__main__':main()
