import json
from pathlib import Path
import sys
import unittest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'eval'))
from evaluate import model_views_for

class AblationTest(unittest.TestCase):
    def test_only_selected_role_history_changes(self):
        views=[]
        for role in ('MINER','BUILDER','CRAFTER'):
            obs={'role':role,'goal':'cow','nested':{'values':[1,2]},'selected_action_history':['DOWN']*5}
            views.append({'role':role,'allowed_actions':['DOWN'], 'messages':[{'role':'system','content':'system'},{'role':'user','content':json.dumps(obs)}]})
        before=json.dumps(views,sort_keys=True)
        changed=model_views_for(views,{'CRAFTER'})
        self.assertEqual(json.dumps(views,sort_keys=True),before)
        self.assertEqual(changed[:2],views[:2])
        original=json.loads(views[2]['messages'][1]['content'])
        actual=json.loads(changed[2]['messages'][1]['content'])
        self.assertEqual(actual.pop('selected_action_history'),[])
        original.pop('selected_action_history')
        self.assertEqual(actual,original)
        self.assertIs(model_views_for(views,set()),views)

if __name__=='__main__':unittest.main()
