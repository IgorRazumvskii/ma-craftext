#!/usr/bin/env python3
"""Build baseline-target and event-window sequence experiments from the same split.

One role per invocation. Saved messages contain only the current observation,
its target action and up to two contiguous earlier turns. Event windows are used
for selecting targets only, never appended as future context.
"""
import argparse,collections,hashlib,json,pathlib,random
from sft_records import ineffective_reason,validate_record

ROLES=('MINER','BUILDER','CRAFTER')
def row_key(row):
 m=row['metadata'];return (m['source'],m['trajectory_id'],m['step_id'])
def view(row):return json.loads(row['messages'][1]['content'])
def eligible(row,role):
 v,act=validate_record(row,role);return not ineffective_reason(v,act)
def sha(path):
 d=hashlib.sha256()
 with path.open('rb') as f:
  for chunk in iter(lambda:f.read(1024*1024),b''):d.update(chunk)
 return d.hexdigest()
def read_rows(path,role):
 rows=[];seen=set()
 with path.open() as f:
  for line in f:
   row=json.loads(line);k=row_key(row)
   if k in seen:raise ValueError('duplicate prepared example')
   if not eligible(row,role):raise ValueError('prepared record excluded by current filter')
   seen.add(k);rows.append(row)
 return rows

def choose(base,choices,limit,seed):
 rng=random.Random(seed); out=list(base); basekeys={row_key(r) for r in base};allkeys=set(basekeys); slots=collections.defaultdict(list)
 for i,r in enumerate(base):slots[(r['metadata']['source'],r['metadata']['task_name'])].append(i)
 for x in slots.values():rng.shuffle(x)
 choices=list(choices);rng.shuffle(choices);n=0;by_skill=collections.Counter();used_ep=collections.Counter();selected_events={}
 for row,skill,event_step in choices:
  k=row_key(row);m=row['metadata'];ep=(m['source'],m['trajectory_id']);g=(m['source'],m['task_name'])
  if k in allkeys or k in basekeys or used_ep[ep]>=2 or not slots[g]:continue
  idx=slots[g].pop();allkeys.remove(row_key(out[idx]));out[idx]=row;allkeys.add(k);used_ep[ep]+=1;n+=1;by_skill[skill]+=1;selected_events[k]={'skill':skill,'event_step':event_step}
  if n>=limit:break
 if len(allkeys)!=len(out):raise ValueError('duplicate target')
 before=collections.Counter((r['metadata']['source'],r['metadata']['task_name']) for r in base);after=collections.Counter((r['metadata']['source'],r['metadata']['task_name']) for r in out)
 if before!=after:raise ValueError('task/source counts changed')
 return out,n,dict(by_skill),selected_events

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=pathlib.Path,required=True);p.add_argument('--selected',type=pathlib.Path,required=True);p.add_argument('--skills',type=pathlib.Path,required=True);p.add_argument('--role',choices=ROLES,required=True);p.add_argument('--output',type=pathlib.Path,required=True);p.add_argument('--variant',choices=['control','events'],required=True);p.add_argument('--window-before',type=int,default=3);p.add_argument('--window-after',type=int,default=1);p.add_argument('--context-turns',type=int,choices=[1,2],default=2);p.add_argument('--max-replacements',type=int,default=1200);p.add_argument('--seed',type=int,default=42);a=p.parse_args()
 if a.output.exists() or min(a.window_before,a.window_after,a.max_replacements)<0:raise ValueError('Invalid output or limits')
 for root in (a.selected,a.skills):
  if (root/'INCOMPLETE').exists():raise ValueError('Incomplete source dataset')
 control=json.loads((a.selected/'report.json').read_text());source_report=json.loads((a.skills/'report.json').read_text());role_dir=a.role.lower()
 a.output.mkdir(parents=True);(a.output/'INCOMPLETE').write_text('build in progress\n');dest=a.output/'roles'/role_dir;dest.mkdir(parents=True)
 out_hashes={}; splits={}; prompt=None; episode_splits={}; note='Only contiguous recorded context, no future input; empty test. World seeds are not verified.'
 for split in ('train','validation'):
  selected_file=a.selected/'roles'/role_dir/(split+'.jsonl'); selected_meta=control['roles'][a.role]['files'][split]
  if sha(selected_file)!=selected_meta['sha256']:raise ValueError('Selected dataset hash mismatch')
  base=read_rows(selected_file,a.role)
  if len(base)!=selected_meta['rows']:raise ValueError('Selected row count mismatch')
  for row in base:
   m=row['metadata'];ep=(m['source'],m['trajectory_id']);old=episode_splits.setdefault(ep,split)
   if old!=split:raise ValueError('Episode crosses split')
  # Event keys are derived exclusively from the train audit. Background is not an event.
  events={}
  if split=='train' and a.variant=='events':
   audit=a.skills/(role_dir+'-train-audit.jsonl')
   with audit.open() as f:
    for line in f:
     x=json.loads(line)
     if x['role']!=a.role:raise ValueError('Event role mismatch')
     if x['skill']=='background':continue
     key=(x['source'],x['trajectory_id'],x['step_id'])
     if key in events:raise ValueError('Duplicate event key')
     events[key]=x['skill']
  candidate_events=collections.defaultdict(list)
  for (source,tid,step),skill in events.items():
   for offset in range(-a.window_before,a.window_after+1):
    if step+offset>=0:candidate_events[(source,tid,step+offset)].append((step,skill))
  target_keys={row_key(r) for r in base}|set(candidate_events)
  required=set(target_keys)
  # Include intermediate steps for testing event continuity, plus target context.
  for source,tid,step in target_keys:
   for off in range(1,a.context_turns+1):
    if step>=off:required.add((source,tid,step-off))
  # Original records were retained for every step needed between target and event.
  for (source,tid,step),links in candidate_events.items():
   for event_step,_ in links:
    for k in range(min(step,event_step),max(step,event_step)+1):required.add((source,tid,k))
  found={};original=a.data/'roles'/role_dir/(split+'.jsonl');digest=hashlib.sha256();line_count=0
  with original.open('rb') as f:
   for raw in f:
    digest.update(raw);line_count+=1;row=json.loads(raw);k=row_key(row)
    if k in required:
     if k in found:raise ValueError('Duplicate original step')
     found[k]=row
  expected=control['roles'][a.role]['baseline_input_sha256'][split];skill_original=source_report['splits'][split]['input_prefixes'][a.role]
  if digest.hexdigest()!=expected or not skill_original['complete_file_hash'] or skill_original['sha256']!=expected:raise ValueError('Original data provenance mismatch')
  for row in base:
   k=row_key(row)
   if k not in found or found[k]!=row:raise ValueError('Selected example differs from original')
  choices=[]
  for key,links in candidate_events.items():
   row=found.get(key)
   if row is None or not eligible(row,a.role):continue
   source,tid,step=key
   for event_step,skill in links:
    chain=[found.get((source,tid,s)) for s in range(min(step,event_step),max(step,event_step)+1)]
    if all(chain) and all(r['metadata']['task_name']==row['metadata']['task_name'] and view(r)['goal']==view(row)['goal'] for r in chain):choices.append((row,skill,event_step));break
  anchors,n,skills,selected_events=choose(base,choices,a.max_replacements,a.seed) if events and a.max_replacements else (base,0,{}, {})
  counts=collections.Counter();digest_out=hashlib.sha256()
  with (dest/(split+'.jsonl')).open('xb') as f:
   for row in anchors:
    m=row['metadata'];source,tid,step=row_key(row);context=[]
    for d in range(1,a.context_turns+1):
     prev=found.get((source,tid,step-d))
     if prev is None:break
     if prev['metadata']['role']!=a.role or prev['metadata']['task_name']!=m['task_name'] or view(prev)['goal']!=view(row)['goal'] or prev['messages'][0]!=row['messages'][0]:raise ValueError('Context identity mismatch')
     context.append(prev)
    context.reverse();messages=[row['messages'][0]]
    for r in context:messages.extend(r['messages'][1:])
    messages.extend(row['messages'][1:]);meta=dict(m);meta.update(sequence_format='mappo_sequence_v1',sequence_context_steps=[r['metadata']['step_id'] for r in context],sequence_source='0:0')
    if row_key(row) in selected_events:meta['event_selection']=selected_events[row_key(row)]
    rec={'messages':messages,'metadata':meta};raw=(json.dumps(rec,ensure_ascii=False,separators=(',',':'))+'\n').encode();f.write(raw);digest_out.update(raw);counts[str(len(context))]+=1
    if prompt is None:prompt=messages[0]['content']
    if messages[0]['content']!=prompt:raise ValueError('System prompt changed')
  out_hashes[split]=digest_out.hexdigest();splits[split]={'rows':len(anchors),'context_lengths':dict(counts),'event_seeds':len(events),'candidate_records':len(choices),'replaced':n,'by_skill':skills,'original_sha256':expected,'original_rows':line_count};print(split,json.dumps(splits[split]),flush=True)
 (dest/'test.jsonl').write_bytes(b'');out_hashes['test']=hashlib.sha256(b'').hexdigest()
 report={'role':a.role,'format_version':'mappo_sequence_v1','variant':a.variant,'context_turns':a.context_turns,'files_sha256':out_hashes,'system_prompt':prompt,'splits':splits,'seed':a.seed,'window_before':a.window_before,'window_after':a.window_after,'max_replacements':a.max_replacements,'builder_sha256':sha(pathlib.Path(__file__)),'selection_source_report':sha(a.selected/'report.json'),'skill_audit_sha256':sha(a.skills/(role_dir+'-train-audit.jsonl')) if a.variant=='events' else None,'note':note}
 (a.output/'sequence_report.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n');(a.output/'INCOMPLETE').unlink();print('Ready:',a.output,flush=True)
if __name__=='__main__':main()
