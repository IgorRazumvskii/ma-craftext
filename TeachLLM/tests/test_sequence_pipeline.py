import json
from pathlib import Path
import sys
import tempfile
import unittest
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'data'),str(ROOT/'tests'),str(ROOT/'eval')]
from test_sft_pipeline import record
from sft_records import scan_role, encode_record
from build_sequence_sft import build
from sequence_records import scan_sequences
from evaluate import add_sequence_context

class PrefixTokenizer:
    def apply_chat_template(self,messages,tokenize,add_generation_prompt):
        n=sum(len(m['content']) for m in messages)
        return [1]*n + ([2] if add_generation_prompt else [])

class SequenceTest(unittest.TestCase):
    def make_source(self,root):
        role=root/'roles/crafter';role.mkdir(parents=True)
        for split,tid,steps in [('train',1,[0,1,3,4,5]),('validation',2,[0,1,2]),('test',3,[0])]:
            rows=[]
            for i in steps:
                r=record('CRAFTER',tid=tid);r['metadata']['step_id']=i;r['metadata']['source']='rl'
                rows.append(r)
            (role/(split+'.jsonl')).write_text(''.join(json.dumps(r)+'\n' for r in rows))
    def test_build_keeps_anchors_never_bridges_gap_or_split(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);data=root/'data';self.make_source(data)
            entries,audit=scan_role([data],'CRAFTER')
            cfg={'role':'CRAFTER','keep_ineffective':False,'max_train':0,'max_validation':0,'seed':42,'balance_tasks':True}
            contract={'config':cfg,'files':audit['files'],'selected':{'train_by_task':{'COLLECT_WOOD':5},'train_by_record_source':{'rl':5}}}
            base=root/'baseline';base.mkdir();(base/'run_config.json').write_text(json.dumps(contract))
            out=root/'out';report=build(data,base,out,'CRAFTER',2)
            self.assertEqual(report['counts_by_context_turns']['train'],{'0':2,'1':2,'2':1})
            rows=[json.loads(line) for line in (out/'roles/crafter/train.jsonl').read_text().splitlines()]
            contexts={r['metadata']['step_id']:r['metadata']['sequence_context_steps'] for r in rows}
            self.assertEqual(contexts,{0:[],1:[0],3:[],4:[3],5:[3,4]})
            indexed,_=scan_sequences(out,'CRAFTER',2)
            self.assertEqual(len(indexed['train']),5);self.assertEqual(len(indexed['validation']),3);self.assertEqual(len(indexed['test']),0)
            with (out/'roles/crafter/train.jsonl').open('a') as f:f.write(' ')
            with self.assertRaisesRegex(ValueError,'checksum'):scan_sequences(out,'CRAFTER',2)
    def test_context_input_is_causal_and_does_not_mutate_views(self):
        views=[{'role':'CRAFTER','messages':[{'role':'system','content':'s'},{'role':'user','content':'now'}]}]
        previous={'CRAFTER':[({'role':'user','content':'old'},{'role':'assistant','content':'<action>UP</action>'})]}
        result=add_sequence_context(views,previous,{'CRAFTER'},2)
        self.assertEqual([x['content'] for x in result[0]['messages']],['s','old','<action>UP</action>','now'])
        self.assertEqual(views[0]['messages'][1]['content'],'now')

if __name__=='__main__':unittest.main()

class SequencePrefixTest(unittest.TestCase):
    def test_only_final_answer_is_supervised(self):
        class ChatTokenizer:
            def apply_chat_template(self, messages, tokenize, add_generation_prompt):
                out=[]
                for m in messages:
                    out.extend({'system':[1,2], 'user':[3,4], 'assistant':[5,6]}[m['role']])
                if add_generation_prompt:out.append(5)
                return out
        row={'messages':[{'role':'system','content':'s'}, {'role':'user','content':'old'},
                         {'role':'assistant','content':'a'}, {'role':'user','content':'now'},
                         {'role':'assistant','content':'b'}]}
        e=encode_record(ChatTokenizer(),row,100)
        self.assertEqual(e['labels'],[-100]*9+[6])

class SequenceRolloutTest(unittest.TestCase):
    def test_rollout_passes_only_past_turns_and_logs_actual_input(self):
        from unittest.mock import patch
        import evaluate
        class FakeEnv:
            def __init__(self,*args):
                self.ready={'tasks':['COLLECT_WOOD'],'instructions':['wood'],'instruction_to_task':[0]};self.n=0
            def request(self,**kw):
                if kw['cmd']=='reset':return {'views':self.views()}
                if kw['cmd']=='step':
                    self.n+=1;return {'done':self.n==3,'success':self.n==3,'views':[] if self.n==3 else self.views()}
                raise AssertionError(kw)
            def views(self):
                return [{'role':r,'allowed_actions':['NOOP'],'messages':[{'role':'system','content':'s'},{'role':'user','content':json.dumps({'step':self.n})}]} for r in ('MINER','BUILDER','CRAFTER')]
            def close(self):pass
        class FakePolicy:
            def __init__(self,*args,**kwargs):
                self.contracts={r:{'config':{'sequence_context_turns':2 if r=='CRAFTER' else 0}} for r in ('MINER','BUILDER','CRAFTER')}
                self.lengths=[]
            def act(self,role,messages,allowed):
                if role=='CRAFTER':self.lengths.append(len(messages))
                return {'raw':'<action>NOOP</action>','action':'NOOP','error':None}
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);cases=root/'cases.json';out=root/'out'
            cases.write_text(json.dumps([{'instruction_idx':0,'seed':2}]))
            argv=['evaluate','--miner','m','--builder','b','--crafter','c','--cases',str(cases),'--output',str(out),'--sequence-role','CRAFTER']
            with patch.object(evaluate,'Environment',FakeEnv),patch.object(evaluate,'ModelPolicy',FakePolicy),patch.object(sys,'argv',argv):evaluate.main()
            rows=[json.loads(line) for line in (out/'steps.jsonl').read_text().splitlines()]
            self.assertEqual([len(x['model_views'][2]['messages']) for x in rows],[2,4,6])
            self.assertEqual(json.loads(rows[2]['model_views'][2]['messages'][-1]['content'])['step'],2)
            self.assertEqual(json.loads(rows[2]['model_views'][2]['messages'][1]['content'])['step'],0)
            self.assertEqual(json.loads(rows[2]['views'][2]['messages'][1]['content'])['step'],2)
