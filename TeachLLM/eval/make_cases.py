#!/usr/bin/env python3
"""Create fixed environment cases using the actual configured instruction catalogue."""
import argparse
import json
from pathlib import Path
import random
import sys
from evaluate import Environment


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--env-python', default=sys.executable)
    p.add_argument('--config', default='easy_train')
    p.add_argument('--tasks', nargs='+', required=True)
    p.add_argument('--episodes-per-task', type=int, default=10)
    p.add_argument('--seed-start', type=int, required=True, help='Reserve disjoint development/test seed ranges yourself')
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if args.episodes_per_task < 1 or args.seed_start < 0: raise ValueError('Invalid case budget')
    if args.output.exists(): raise ValueError('Output must be new')
    env = Environment(args.env_python, args.config)
    try:
        cases = []; rng = random.Random(args.seed_start)
        if len(set(args.tasks)) != len(args.tasks): raise ValueError('Duplicate task')
        for task in args.tasks:
            if task not in env.ready['tasks']: raise ValueError(f'Unknown task {task}')
            index = env.ready['tasks'].index(task)
            instructions = [i for i,t in enumerate(env.ready['instruction_to_task']) if t == index]
            for _ in range(args.episodes_per_task):
                instruction = rng.choice(instructions)
                cases.append({'instruction_idx':instruction,'seed':args.seed_start+len(cases), 'task':task,
                              'instruction_text':env.ready['instructions'][instruction]})
        if cases[-1]['seed'] >= 2**32: raise ValueError('Seed range exceeds uint32')
        with args.output.open('x') as f: json.dump(cases,f,indent=2)
    finally: env.close()


if __name__ == '__main__': main()
