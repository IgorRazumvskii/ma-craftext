#!/usr/bin/env python3
"""Build a small, biased feasibility sample, not a production training dataset."""
import argparse,collections,hashlib,heapq,json,pathlib


class EpisodeSampler:
 def __init__(self,capacity,seed): self.capacity=capacity;self.seed=seed;self.items={};self.heap=[]
 def add(self,key,step,value):
  token=json.dumps([self.seed,key],separators=(',',':')).encode();rank=int.from_bytes(hashlib.sha256(token).digest()[:8],'big'); step_token=json.dumps([self.seed,key,step],separators=(',',':')).encode();step_rank=int.from_bytes(hashlib.sha256(step_token).digest()[:8],'big')
  old=self.items.get(key)
  if old is not None:
   if old[1]<=step_rank:return
   self.items[key]=(rank,step_rank,value);return
  while self.heap and (self.heap[0][1] not in self.items or self.items[self.heap[0][1]][0]!=-self.heap[0][0]):heapq.heappop(self.heap)
  if old is None and len(self.items)>=self.capacity:
   worst=-self.heap[0][0]
   if rank>=worst:return
   _,drop=heapq.heappop(self.heap);del self.items[drop]
  self.items[key]=(rank,step_rank,value);heapq.heappush(self.heap,(-rank,key))
 def values(self): return [v for _,_,v in sorted(self.items.values(),key=lambda x:x[0])]

ROLES=('MINER','BUILDER','CRAFTER'); MOVES={'UP':(-1,0),'DOWN':(1,0),'LEFT':(0,-1),'RIGHT':(0,1)}; FACE={'north':(-1,0),'south':(1,0),'west':(0,-1),'east':(0,1)}
def unpack(r):return json.loads(r['messages'][1]['content'])
def action(r):return r['messages'][2]['content'].removeprefix('<action>').removesuffix('</action>')
def same_step(a,b):
 x,y=a['metadata'],b['metadata'];return (x['source'],x['trajectory_id'],x['role'],x['step_id']+1)==(y['source'],y['trajectory_id'],y['role'],y['step_id'])
def classify(a,b):
 if not same_step(a,b):return None
 v,w=unpack(a),unpack(b);r=a['metadata']['role'];act=action(a);inv=v['inventory']; nxt=w['inventory']
 if r=='MINER' and act=='DO' and nxt['wood']>inv['wood']:
  d=FACE.get(v['facing']);grid=[x.split() for x in v['observation']['terrain_rows']]
  if d and len(grid)==9 and all(len(x)==11 for x in grid) and grid[4+d[0]][5+d[1]]=='tree':return ('wood_observed',{'wood_delta':nxt['wood']-inv['wood']})
 if r=='BUILDER' and act=='MAKE_WOOD_PICKAXE' and inv['pickaxe_tier']<1 and nxt['pickaxe_tier']==1:return ('wood_pickaxe_observed',{'tier_before':inv['pickaxe_tier'],'tier_after':nxt['pickaxe_tier']})
 if act in ('GIVE_TO_TEAMMATE_1','GIVE_TO_TEAMMATE_2'):
  decrease={k:[x,nxt[k]] for k,x in inv.items() if isinstance(x,(int,float)) and k in nxt and nxt[k]<x}
  if decrease:return ('transfer_candidate',{'decreases':decrease,'slot':int(act[-1])})
 if r=='CRAFTER' and 'EAT_COW' in a['metadata']['task_name']:
  cows=[e for e in v['observation']['visible_entities'] if e.get('type')=='cow' and e.get('kind')=='passive_mob' and isinstance(e.get('relative'),list) and len(e['relative'])==2]
  if cows:
   dy,dx=min((e['relative'] for e in cows),key=lambda p:abs(p[0])+abs(p[1]));dist=abs(dy)+abs(dx)
   if act in MOVES and dist>1:
    move=MOVES[act];proposed=abs(dy-move[0])+abs(dx-move[1]);
    if proposed<dist:return ('cow_direction_candidate',{'relative':[dy,dx],'assumption':'direction points toward visible cow; movement and future cow position not verified'})
   if act=='DO' and FACE.get(v['facing'])==(dy,dx):return ('cow_facing_do_candidate',{'relative':[dy,dx],'assumption':'cow is in front; outcome not verified'})
 return None

def main():
 p=argparse.ArgumentParser();p.add_argument('--data',type=pathlib.Path,required=True);p.add_argument('--output',type=pathlib.Path,required=True);p.add_argument('--max-records',type=int,default=0,help='0 scans full files');p.add_argument('--cap',type=int,default=500);p.add_argument('--seed',type=int,default=42);a=p.parse_args()
 if a.max_records<0 or a.cap<1 or a.output.exists():raise ValueError('invalid limits or output exists')
 a.output.mkdir(parents=True);(a.output/'INCOMPLETE').write_text('in progress\n');report={'type':'skill_full_candidates_v1','limits':{'records_per_role_split':a.max_records,'cap_per_group':a.cap,'seed':a.seed},'note':'Hash-selected distinct episodes; natural-distribution validation and coverage analysis required. Observed transitions are not proof of cause.','splits':{}};spliteps={};
 for split in ('train','validation'):
  selected=[];stats=collections.Counter();episodes=set();hashes={}; backgrounds={}; samplers={}
  for role in ROLES:
   prev=None;path=a.data/'roles'/role.lower()/(split+'.jsonl');sha=hashlib.sha256();n=0; background=EpisodeSampler(a.cap*2,[a.seed,split,role,'background'])
   with path.open('rb') as f:
    for raw in f:
     if a.max_records and n>=a.max_records:break
     sha.update(raw);n+=1;row=json.loads(raw);m=row['metadata'];episodes.add((m['source'],m['trajectory_id']))
     if m['role']!=role:raise ValueError('role mismatch')
     background.add((m['source'],m['trajectory_id']),m['step_id'],row)
     if prev:
      c=classify(prev,row)
      if c:
       skill,ev=c;meta=prev['metadata'];group=(role,skill,meta['source']);stats['found/'+ '/'.join(group)]+=1; ep=(role,skill,meta['source'],meta['trajectory_id'])
       if group not in samplers:samplers[group]=EpisodeSampler(a.cap*20 if skill=='transfer_candidate' else a.cap,[a.seed,split,*group])
       samplers[group].add((meta['source'],meta['trajectory_id']),meta['step_id'],{'row':prev,'skill':skill,'evidence':ev})
     prev=row
   backgrounds[role]=background.values()
   hashes[role]={'sha256':sha.hexdigest(),'records':n,'complete_file_hash':not bool(a.max_records)};print(split,role,n,flush=True)
  selected=[item for sampler in samplers.values() for item in sampler.values()]
  spliteps[split]=episodes
  needed=set()
  for s in selected:
   if s['skill']=='transfer_candidate':
    m=s['row']['metadata'];rid=[i for i in range(3) if i!=m['agent_id']][s['evidence']['slot']-1];s['receiver']=rid
    for step in (m['step_id'],m['step_id']+1):needed.add((rid,m['source'],m['trajectory_id'],step))
  found={}
  for rid,role in enumerate(ROLES):
   with (a.data/'roles'/role.lower()/(split+'.jsonl')).open() as f:
    for i,line in enumerate(f):
     if a.max_records and i>=a.max_records:break
     row=json.loads(line);m=row['metadata'];key=(rid,m['source'],m['trajectory_id'],m['step_id'])
     if key in needed:
      if key in found:raise ValueError('duplicate recipient step')
      found[key]=unpack(row)['inventory']
  saved_groups=collections.Counter()
  for role in ROLES:
   dest=a.output/'roles'/role.lower();dest.mkdir(parents=True,exist_ok=True)
   with (dest/(split+'.jsonl')).open('x') as out, (a.output/(role.lower()+'-'+split+'-audit.jsonl')).open('x') as audit:
    for s in selected:
     m=s['row']['metadata']
     if m['role']!=role:continue
     ev=s['evidence'];skill=s['skill']
     if skill=='transfer_candidate':
      base=(s['receiver'],m['source'],m['trajectory_id']);before=found.get(base+(m['step_id'],));after=found.get(base+(m['step_id']+1,));
      if before is None or after is None:stats['transfer/missing_recipient']+=1;continue
      increases={k:[before[k],after[k]] for k in ev['decreases'] if k in before and after[k]>before[k]}
      if not increases:stats['transfer/no_matching_increase']+=1;continue
      ev={**ev,'recipient_id':s['receiver'],'matching_increases':increases,'caveat':'simultaneous actions; attribution not certain'};skill='transfer_matched_candidate'
     group=(role,skill,m['source'])
     if saved_groups[group]>=a.cap:continue
     saved_groups[group]+=1
     row=s['row'];out.write(json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\n');audit.write(json.dumps({'source':m['source'],'trajectory_id':m['trajectory_id'],'step_id':m['step_id'],'role':role,'skill':skill,'evidence':ev},ensure_ascii=False)+'\n');stats['saved/'+role+'/'+skill+'/'+m['source']]+=1
    existing={(s['row']['metadata']['source'],s['row']['metadata']['trajectory_id'],s['row']['metadata']['step_id']) for s in selected if s['row']['metadata']['role']==role}
    background_seen=set(); background_saved=0
    for row in backgrounds[role]:
     m=row['metadata'];key=(m['source'],m['trajectory_id'],m['step_id']);ep=(m['source'],m['trajectory_id'])
     if key in existing or ep in background_seen:continue
     if background_saved>=a.cap:break
     background_seen.add(ep);background_saved+=1
     out.write(json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\n');audit.write(json.dumps({'source':m['source'],'trajectory_id':m['trajectory_id'],'step_id':m['step_id'],'role':role,'skill':'background','evidence':{'sampling':'deterministic hash-selected episodes and step'}},ensure_ascii=False)+'\n');stats['saved/'+role+'/background/'+m['source']]+=1
  report['splits'][split]={'counts':dict(stats),'input_prefixes':hashes,'scanned_episodes':len(episodes)}
 if spliteps['train'] & spliteps['validation']:raise ValueError('episode overlaps between scanned splits')
 for role in ROLES:(a.output/'roles'/role.lower()/'test.jsonl').write_text('')
 report['episode_overlap_scanned']=0;(a.output/'report.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n');(a.output/'INCOMPLETE').unlink();print(json.dumps(report['splits'],ensure_ascii=False),flush=True)
if __name__=='__main__':main()
