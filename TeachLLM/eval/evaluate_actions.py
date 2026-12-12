#!/usr/bin/env python3
"""Offline exact action match on a fixed validation/test sample (not environment SR)."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from model_policy import ModelPolicy
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'data'))
from sft_records import ROLES, read_entry, scan_role, select_entries, validate_record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', action='append', type=Path, required=True)
    p.add_argument('--role', choices=ROLES, required=True)
    p.add_argument('--adapter', type=Path, required=True)
    p.add_argument('--split', choices=['validation','test'], default='validation')
    p.add_argument('--limit', type=int, default=500)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--max-length', type=int, default=2048)
    p.add_argument('--device', choices=['auto','cpu','cuda'], default='auto')
    p.add_argument('--quantize', action='store_true')
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if args.output.exists(): raise ValueError('Output must be new')
    entries, _ = scan_role(args.data, args.role, drop_ineffective=False)
    selected = select_entries(entries[args.split], args.limit, args.seed)
    if not selected: raise ValueError('Empty evaluation split')
    policy = ModelPolicy({args.role:args.adapter}, device=args.device, quantize=args.quantize, max_length=args.max_length)
    if policy.contracts[args.role]['config'].get('sequence_context_turns', 0):
        raise ValueError('This action evaluator supports single-state adapters only; sequence evaluation needs matching past turns')
    actions, correct, errors = Counter(), Counter(), Counter(); predictions = []
    for entry in selected:
        row = read_entry(entry); view, expected = validate_record(row, args.role)
        answer = policy.act(args.role, row['messages'][:2], view['allowed_actions'])
        actions[expected] += 1
        # A parse failure falling back to NOOP is NOT a correct NOOP prediction.
        correct[expected] += int(answer['error'] is None and answer['action'] == expected)
        if answer['error']: errors[answer['error']] += 1
        predictions.append({'metadata':row['metadata'], 'source':entry.source, 'expected':expected, **answer})
    per_action = {a:correct[a]/n for a,n in actions.items()}
    result = {'split':args.split,'seed':args.seed,'examples':len(selected),'exact_match':sum(correct.values())/len(selected),
              'macro_action_accuracy':sum(per_action.values())/len(per_action), 'per_action':per_action,
              'action_counts':dict(actions),'errors':dict(errors),'predictions':predictions}
    with args.output.open('x') as f: json.dump(result, f, indent=2)
    print(json.dumps({k:v for k,v in result.items() if k != 'predictions'},indent=2))


if __name__ == '__main__': main()
