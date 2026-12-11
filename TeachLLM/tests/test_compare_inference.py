import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'eval'))
import compare_inference as m

class FakePolicy:
    def act(self,role,messages,allowed):
        obs=json.loads(messages[1]['content'])
        return {'action': 'DOWN' if obs['selected_action_history'] else 'UP', 'error':None, 'raw':'ok'}

class CompareTest(unittest.TestCase):
    def test_select_and_intervene_only_on_history(self):
        with tempfile.TemporaryDirectory() as t:
            path=Path(t)/'steps.jsonl';rows=[]
            for i in range(10):
                views=[{'role':r,'messages':[{'role':'system','content':'system'}, {'role':'user','content':json.dumps({'selected_action_history':['DOWN']*min(i,5),'goal':'cow','nested':{'x':1}})}], 'allowed_actions':['UP','DOWN']} for r in m.ROLES]
                rows.append({'seed':1,'instruction_idx':13,'step':i,'views':views,'answers':[{'action':'DOWN','error':None,'raw':'ok'}]*3})
            path.write_text(''.join(json.dumps(r)+'\n' for r in rows)+'{partial')
            selected,_=m.load_states(path,'CRAFTER',1,13,5,3)
            self.assertEqual([x['step'] for x in selected],[5,7,9])
            view=selected[0]['view']; old=json.loads(view['messages'][1]['content']); new=json.loads(m.without_history(view)[1]['content'])
            self.assertEqual(new['selected_action_history'],[])
            self.assertEqual({k:v for k,v in old.items() if k!='selected_action_history'}, {k:v for k,v in new.items() if k!='selected_action_history'})
            self.assertEqual(old['selected_action_history'],['DOWN']*5)
            answers=m.inference(FakePolicy(),'CRAFTER',selected)
            summary=m.summarize(answers,answers)
            self.assertEqual(summary['baseline_action_mismatches'],0)
            self.assertEqual(summary['history_changed_action_baseline'],3)
            self.assertEqual(summary['quantization_changed_action_original_history'],0)

    def test_reject_ambiguous_instruction(self):
        with tempfile.TemporaryDirectory() as t:
            path=Path(t)/'steps.jsonl';v={'role':'CRAFTER','messages':[{}, {'content':'{"selected_action_history": []}'}]}
            rows=[{'seed':1,'instruction_idx':i,'step':5,'views':[{}, {},v],'answers':[{}, {},{}]} for i in (0,1)]
            path.write_text(''.join(json.dumps(r)+'\n' for r in rows))
            with self.assertRaisesRegex(ValueError,'multiple instructions'):m.load_states(path,'CRAFTER',1,None,0,10)

if __name__=='__main__':unittest.main()
