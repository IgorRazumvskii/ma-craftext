import copy
import json
from pathlib import Path
import sys
import unittest
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'train'), str(ROOT/'tests')]
from train_sft import clear_selected_history
from test_sft_pipeline import record

class HistoryDropoutTest(unittest.TestCase):
    def sample(self):
        r=record('CRAFTER')
        v=json.loads(r['messages'][1]['content'])
        v['selected_action_history']=['UP','DOWN','DOWN']
        r['messages'][1]['content']=json.dumps(v,ensure_ascii=False,separators=(',',':'))
        return r
    def test_mask_preserves_target_and_all_other_fields(self):
        r=self.sample();old=copy.deepcopy(r)
        self.assertTrue(clear_selected_history(r,'0:0',42,1))
        oldv=json.loads(old['messages'][1]['content']);newv=json.loads(r['messages'][1]['content'])
        self.assertEqual(newv.pop('selected_action_history'),[])
        oldv.pop('selected_action_history');self.assertEqual(newv,oldv)
        self.assertEqual(r['messages'][0],old['messages'][0]);self.assertEqual(r['messages'][2],old['messages'][2])
        self.assertEqual(r['metadata'],old['metadata'])
    def test_zero_and_empty_are_unchanged(self):
        r=self.sample();old=copy.deepcopy(r)
        self.assertFalse(clear_selected_history(r,'0:0',42,0));self.assertEqual(r,old)
        v=json.loads(r['messages'][1]['content']);v['selected_action_history']=[]
        r['messages'][1]['content']=json.dumps(v)
        self.assertFalse(clear_selected_history(r,'0:0',42,1))
    def test_mask_is_repeatable_and_keyed_by_step(self):
        decisions=[]
        for step in range(1000):
            a=self.sample();a['metadata']['step_id']=step;b=copy.deepcopy(a)
            result=clear_selected_history(a,'0:0',42,.5)
            self.assertEqual(result,clear_selected_history(b,'0:0',42,.5));self.assertEqual(a,b)
            decisions.append(result)
        self.assertGreater(sum(decisions),400);self.assertLess(sum(decisions),600)

if __name__=='__main__':unittest.main()
