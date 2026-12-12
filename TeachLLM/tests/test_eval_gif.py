"""Exercise task enumeration and per-episode GIF orchestration without GPU."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'eval'))
import evaluate
import make_cases

class FakeEnv:
    def __init__(self, *args):
        self.ready={'tasks':['COLLECT_WOOD','PLACE_FURNACE'], 'instructions':['wood','furnace'], 'instruction_to_task':[0,1]}
    def request(self, **kw):
        if kw['cmd']=='reset':
            return {'views':[{'role':r,'messages':[], 'allowed_actions':['NOOP']} for r in ('MINER','BUILDER','CRAFTER')]}
        if kw['cmd']=='step': return {'done':True, 'success':True, 'views':[]}
        if kw['cmd']=='save_gif':
            Path(kw['path']).write_bytes(b'GIF89a'); return {'frames':2}
        raise AssertionError(kw)
    def close(self): pass

class FakePolicy:
    def __init__(self,*args,**kwargs): self.contracts={r:{'config':{}} for r in ('MINER','BUILDER','CRAFTER')}
    def act(self,*args): return {'raw':'<action>NOOP</action>','action':'NOOP','error':None}

class EvalTest(unittest.TestCase):
    def test_all_tasks_and_one_gif_per_episode(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp=Path(tmp); cases=tmp/'cases.json'; output=tmp/'out'
            with patch.object(make_cases,'Environment',FakeEnv), patch.object(sys,'argv',['make_cases','--all-tasks','--episodes-per-task','1','--seed-start','10','--output',str(cases)]): make_cases.main()
            self.assertEqual(len(json.loads(cases.read_text())),2)
            argv=['evaluate','--miner','m','--builder','b','--crafter','c','--cases',str(cases),'--output',str(output),'--gif']
            with patch.object(evaluate,'Environment',FakeEnv), patch.object(evaluate,'ModelPolicy',FakePolicy), patch.object(sys,'argv',argv): evaluate.main()
            episodes=json.loads((output/'episodes.json').read_text())
            self.assertEqual(len(episodes),2)
            self.assertEqual(len(list((output/'gifs').glob('*.gif'))),2)
            self.assertTrue(all(ep['gif_frames']==2 and (output/ep['gif']).is_file() for ep in episodes))
            self.assertEqual(json.loads((output/'summary.json').read_text())['episodes'],2)

if __name__ == '__main__': unittest.main()
