"""Regression tests for the actual messages contract and training/inference boundaries."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'data'), str(ROOT/'train')]
import build_mappo_sft as builder
from sft_records import encode_record, ineffective_reason, parse_action, scan_role, select_entries, validate_record
import test_mappo_sft as fixtures


def record(role='BUILDER', tid=1, action_id=1):
    roles = ['MINER','BUILDER','CRAFTER']; agent = roles.index(role)
    fixture = fixtures.ConversionTests(); fixtures.ConversionTests.setUpClass()
    obs = fixture.observation(agent)
    view = {'goal':'Collect wood.', **builder.describe_obs(obs, agent, [], fixture.classes)}
    action = builder.action_name(action_id, fixture.classes['Action'])
    return {'messages':[{'role':'system','content':(ROOT/'data/prompts/individual.txt').read_text().rstrip('\n')},
                        {'role':'user','content':json.dumps(view,separators=(',',':'))},
                        {'role':'assistant','content':f'<action>{action}</action>'}],
            'metadata':{'trajectory_id':tid,'step_id':0,'agent_id':agent,'role':role,'action_id':action_id,
                        'task_idx':0,'task_name':'COLLECT_WOOD','instruction_idx':0,'source_shard':'fixture.parquet',
                        'format_version':'mappo_structured_v1'}}


class PrefixTokenizer:
    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        return [1,2,3] if add_generation_prompt else [1,2,3,7,8,9]


class PipelineTests(unittest.TestCase):
    def test_strict_answer_and_metadata(self):
        r = record(); validate_record(r, 'BUILDER')
        r['metadata']['action_id'] = 3
        with self.assertRaisesRegex(ValueError,'action_id'): validate_record(r)
        self.assertIsNone(parse_action('I choose <action>LEFT</action>'))
        self.assertIsNone(parse_action('<action>LEFT</action><action>RIGHT</action>'))
        self.assertEqual(parse_action('<action>LEFT</action>'), 'LEFT')

    def test_extra_teacher_context_rejected(self):
        r = record(); v = json.loads(r['messages'][1]['content']); v['search_sector']='UP'
        r['messages'][1]['content'] = json.dumps(v)
        with self.assertRaisesRegex(ValueError,'contract'): validate_record(r)

    def test_loss_mask_and_no_truncation(self):
        result = encode_record(PrefixTokenizer(),record(),6)
        self.assertEqual(result['labels'],[-100,-100,-100,7,8,9])
        with self.assertRaisesRegex(ValueError,'needs 6 tokens'): encode_record(PrefixTokenizer(),record(),5)
        class WrongPrefix(PrefixTokenizer):
            def apply_chat_template(self,*args,**kwargs): return [10,11] if kwargs['add_generation_prompt'] else [1,2,3]
        with self.assertRaisesRegex(ValueError,'prefix'): encode_record(WrongPrefix(),record(),10)

    def test_station_filter_respects_unknown_and_diagonal(self):
        v,_=validate_record(record()); v['inventory'].update(wood=1,stone=1,iron=1,coal=1)
        self.assertEqual(ineffective_reason(v,'MAKE_IRON_PICKAXE'),'craft_without_table')
        grid=[r.split() for r in v['observation']['terrain_rows']]
        grid[3][4]='crafting_table';grid[5][6]='furnace'
        v['observation']['terrain_rows']=[' '.join(r) for r in grid]
        self.assertIsNone(ineffective_reason(v,'MAKE_IRON_PICKAXE'))
        grid[5][6]='unknown';v['observation']['terrain_rows']=[' '.join(r) for r in grid]
        self.assertIsNone(ineffective_reason(v,'MAKE_IRON_PICKAXE'))
        grid[5][6]='grass';v['observation']['terrain_rows']=[' '.join(r) for r in grid]
        self.assertEqual(ineffective_reason(v,'MAKE_IRON_PICKAXE'),'iron_without_furnace')

    def test_no_current_request_does_not_invalidate_trade(self):
        v,_=validate_record(record('MINER'));v['inventory']['wood']=3
        self.assertIsNone(ineffective_reason(v,'GIVE_TO_TEAMMATE_1'))

    def test_scan_detects_leakage_before_capping(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'builder').mkdir()
            for s in ('train','validation','test'):
                (root/'builder'/f'{s}.jsonl').write_text(json.dumps(record(tid=1 if s!='test' else 3))+'\n')
            with self.assertRaisesRegex(ValueError,'crosses splits'): scan_role([root],'BUILDER')

    def test_source_namespacing_and_sampling(self):
        with tempfile.TemporaryDirectory() as tmp:
            roots=[Path(tmp)/s for s in ('rl','heuristic')]
            for root in roots:
                (root/'builder').mkdir(parents=True)
                for i,s in enumerate(('train','validation','test')):
                    (root/'builder'/f'{s}.jsonl').write_text(json.dumps(record(tid=i))+'\n')
            entries,report=scan_role(roots,'BUILDER')
            self.assertEqual(len(entries['train']),2)
            self.assertEqual(select_entries(entries['train'],1,42),select_entries(entries['train'],1,42))
            with self.assertRaisesRegex(ValueError,'listed twice'): scan_role([roots[0],roots[0]],'BUILDER')

    def test_collator_keeps_real_eos_loss(self):
        try: import torch
        except ImportError: self.skipTest('torch not installed')
        from train_sft import AssistantCollator
        batch=AssistantCollator(9)([
            {'input_ids':[1,7,9],'attention_mask':[1,1,1],'labels':[-100,7,9]},
            {'input_ids':[1,9],'attention_mask':[1,1],'labels':[-100,9]}])
        self.assertEqual(batch['labels'].tolist(),[[-100,7,9],[-100,9,-100]])
        self.assertEqual(batch['attention_mask'].tolist(),[[1,1,1],[1,1,0]])


if __name__=='__main__': unittest.main()
