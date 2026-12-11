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
    tasks = p.add_mutually_exclusive_group(required=True)
    tasks.add_argument('--tasks', nargs='+')
    tasks.add_argument('--all-tasks', action='store_true', help='All tasks in the configured environment catalogue')
    p.add_argument('--episodes-per-task', type=int, default=10)
    p.add_argument('--seed-start', type=int, required=True, help='Reserve disjoint development/test seed ranges yourself')
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if args.episodes_per_task < 1 or args.seed_start < 0: raise ValueError('Invalid case budget')
    if args.output.exists(): raise ValueError('Output must be new')
    env = Environment(args.env_python, args.config)
    try:
        cases = []; rng = random.Random(args.seed_start)
        requested = env.ready['tasks'] if args.all_tasks else args.tasks
        if len(set(requested)) != len(requested): raise ValueError('Duplicate task')
        for task in requested:
            if task not in env.ready['tasks']: raise ValueError(f'Unknown task {task}')
            index = env.ready['tasks'].index(task)
            instructions = [i for i,t in enumerate(env.ready['instruction_to_task']) if t == index]
            if not instructions: raise ValueError(f'Task {task} has no instructions in selected config')
            for _ in range(args.episodes_per_task):
                instruction = rng.choice(instructions)
                cases.append({'instruction_idx':instruction,'seed':args.seed_start+len(cases), 'task':task,
                              'instruction_text':env.ready['instructions'][instruction]})
        if cases[-1]['seed'] >= 2**32: raise ValueError('Seed range exceeds uint32')
        with args.output.open('x') as f: json.dump(cases,f,indent=2)
    finally: env.close()


if __name__ == '__main__': main()
