"""Check episode boundaries, future leakage, and paired validation on a synthetic export."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'data'))
spec = importlib.util.spec_from_file_location('build_event_sequence', ROOT / 'data' / 'build_event_sequence.py')
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def row(trajectory, step):
    return {'messages': [{'role': 'system', 'content': 's'},
                         {'role': 'user', 'content': json.dumps({'goal': 'collect'})},
                         {'role': 'assistant', 'content': '<action>DO</action>'}],
            'metadata': {'role': 'MINER', 'source': 'rl', 'trajectory_id': trajectory,
                         'step_id': step, 'task_name': 'x'}}


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    return hashlib.sha256(path.read_bytes()).hexdigest()


class EventSequenceTest(unittest.TestCase):
    def test_build_avoids_gaps_and_future_and_pairs_validation(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); original = root / 'data'; selected = root / 'selected'; skills = root / 'skills'
            source_hashes = {}; files = {}
            for split, trajectory in [('train', 1), ('validation', 2)]:
                source = [row(trajectory, i) for i in [0, 1, 2, 4, 5, 6]]
                source_hashes[split] = write(original / 'roles' / 'miner' / (split + '.jsonl'), source)
                digest = write(selected / 'roles' / 'miner' / (split + '.jsonl'), source[:2])
                files[split] = {'sha256': digest, 'rows': 2}
            (selected / 'report.json').write_text(json.dumps({'roles': {'MINER': {'files': files, 'baseline_input_sha256': source_hashes}}}))
            skills.mkdir()
            (skills / 'report.json').write_text(json.dumps({'splits': {s: {'input_prefixes': {'MINER': {'complete_file_hash': True, 'sha256': h}}} for s, h in source_hashes.items()}}))
            (skills / 'miner-train-audit.jsonl').write_text(json.dumps({'role': 'MINER', 'source': 'rl', 'trajectory_id': 1, 'step_id': 5, 'skill': 'wood_observed'}) + '\n')
            for variant in ('control', 'events'):
                args = ['build', '--data', str(original), '--selected', str(selected), '--skills', str(skills), '--role', 'MINER', '--output', str(root / variant), '--variant', variant, '--max-replacements', '1']
                with patch.object(mod, 'eligible', return_value=True), patch.object(sys, 'argv', args):
                    mod.main()
            records = [json.loads(line) for line in (root / 'events/roles/miner/train.jsonl').read_text().splitlines()]
            self.assertEqual(len(records), 2)
            for record in records:
                m = record['metadata']; steps = m['sequence_context_steps']
                self.assertEqual(steps, list(range(m['step_id'] - len(steps), m['step_id'])))
                self.assertFalse(m['step_id'] >= 4 and 2 in steps)
                self.assertEqual(len(record['messages']), 3 + 2 * len(steps))
            self.assertEqual((root / 'events/roles/miner/validation.jsonl').read_bytes(), (root / 'control/roles/miner/validation.jsonl').read_bytes())


if __name__ == '__main__':
    unittest.main()
