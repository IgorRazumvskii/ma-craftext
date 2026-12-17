#!/usr/bin/env python3
"""Extract conservative event candidates for review, not ready-to-train examples."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

FACING = {'north': (-1, 0), 'south': (1, 0), 'west': (0, -1), 'east': (0, 1)}
ROLES = ('MINER', 'BUILDER', 'CRAFTER')

def candidate(previous, current):
    m, n = previous['metadata'], current['metadata']
    if (m.get('source'), m['trajectory_id'], m['role'], m['step_id'] + 1) != (n.get('source'), n['trajectory_id'], n['role'], n['step_id']): return None
    a, b = [json.loads(row['messages'][1]['content']) for row in (previous, current)]
    action = previous['messages'][2]['content']
    inventory_a, inventory_b = a['inventory'], b['inventory']
    evidence = {}; skill = None
    if m['role'] == 'MINER' and action == '<action>DO</action>' and inventory_b['wood'] > inventory_a['wood']:
        facing = FACING.get(a['facing']); grid = [row.split() for row in a['observation']['terrain_rows']]
        if facing and len(grid) == 9 and all(len(row) == 11 for row in grid) and grid[4+facing[0]][5+facing[1]] == 'tree':
            skill = 'collect_wood'; evidence = {'facing_terrain':'tree', 'wood_before':inventory_a['wood'], 'wood_after':inventory_b['wood']}
    elif m['role'] == 'BUILDER' and action == '<action>MAKE_WOOD_PICKAXE</action>' and inventory_a['pickaxe_tier'] < 1 and inventory_b['pickaxe_tier'] == 1:
        skill = 'make_wood_pickaxe'; evidence = {'pickaxe_tier_before':inventory_a['pickaxe_tier'], 'pickaxe_tier_after':inventory_b['pickaxe_tier']}
    elif action in ('<action>GIVE_TO_TEAMMATE_1</action>', '<action>GIVE_TO_TEAMMATE_2</action>'):
        decreases = {k:[v, inventory_b[k]] for k,v in inventory_a.items() if isinstance(v,(int,float)) and k in inventory_b and inventory_b[k] < v}
        if decreases: skill = 'give_inventory_decrease'; evidence = {'sender_inventory_decreases':decreases, 'receiver_not_verified':True}
    if not skill: return None
    return {'skill':skill,'source':m.get('source'),'trajectory_id':m['trajectory_id'],'role':m['role'],'step_id':m['step_id'],'next_step_id':n['step_id'],'task':m['task_name'],'evidence':evidence,'before':previous,'after':current,'annotation':'candidate only; simultaneous actions may affect observations; after is offline evidence, never input at target step'}

def run(root, out, max_records, cap):
    if out.exists(): raise ValueError('Output exists')
    out.mkdir(parents=True); (out/'INCOMPLETE').write_text('in progress\n')
    summary={'format':'skill_candidate_review_v1','limits':{'records_per_role':max_records,'candidates_per_role_skill_source':cap},'split':'train','files':{},'counts':{},'note':'First records in file order; exploratory sample, not representative, not training data.'}
    for role in ROLES:
        path=root/'roles'/role.lower()/'train.jsonl'; digest=hashlib.sha256(); counts=Counter(); prev=None; read=0; dest=out/(role.lower()+'.jsonl')
        with path.open('rb') as src, dest.open('x') as f:
            for raw in src:
                if read >= max_records: break
                digest.update(raw); read+=1; row=json.loads(raw)
                if row['metadata']['role'] != role: raise ValueError('role mismatch')
                if prev:
                    item=candidate(prev,row)
                    if item:
                        key=(item['skill'],item['source']); counts['observed:'+':'.join(key)]+=1
                        if counts['saved:'+':'.join(key)] < cap:
                            f.write(json.dumps(item,ensure_ascii=False,separators=(',',':'))+'\n'); counts['saved:'+':'.join(key)]+=1
                prev=row
        summary['files'][role]={'path':str(path),'records_read':read,'sha256_prefix':digest.hexdigest(),'complete_file_hash':False};summary['counts'][role]=dict(counts)
        print(role, json.dumps(dict(counts)), flush=True)
    (out/'report.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n'); (out/'INCOMPLETE').unlink()

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--max-records-per-role',type=int,default=100000);p.add_argument('--cap-per-group',type=int,default=25);a=p.parse_args()
    if min(a.max_records_per_role,a.cap_per_group)<=0: p.error('limits must be positive')
    run(a.data,a.output,a.max_records_per_role,a.cap_per_group)
if __name__=='__main__':main()
