#!/usr/bin/env python3
"""Evaluate three role adapters in the real instruction environment; fixed cases, no API."""
import argparse
from collections import Counter, defaultdict
import copy
import json
from pathlib import Path
import subprocess
import sys
from model_policy import ModelPolicy


def model_views_for(views, clear_roles):
    """Change only the policy input; the environment still tracks true history."""
    if not clear_roles: return views
    result = copy.deepcopy(views)
    for view in result:
        if view['role'] in clear_roles:
            messages = view['messages']
            state = json.loads(messages[1]['content'])
            state['selected_action_history'] = []
            messages[1]['content'] = json.dumps(state, ensure_ascii=False, separators=(',', ':'))
    return result


def add_sequence_context(views, previous, roles, turns):
    """Use only previously presented local observations and executed actions."""
    if not roles: return views
    result = copy.deepcopy(views)
    for view in result:
        role = view['role']
        if role in roles:
            messages = view['messages']
            previous_turns = previous[role][-turns:]
            view['messages'] = [messages[0]] + [m for pair in previous_turns for m in pair] + messages[1:]
    return result


class Environment:
    def __init__(self, python, config):
        self.proc = subprocess.Popen([python, '-u', str(Path(__file__).with_name('env_service.py')), '--config', config],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        try: self.ready = self.read()
        except BaseException:
            self.close()
            raise
    def read(self):
        line = self.proc.stdout.readline()
        if not line: raise RuntimeError(f'Environment exited ({self.proc.poll()}); see stderr')
        result = json.loads(line)
        if not result.get('ok'): raise RuntimeError(result.get('error'))
        return result
    def request(self, **payload):
        self.proc.stdin.write(json.dumps(payload)+'\n'); self.proc.stdin.flush()
        return self.read()
    def close(self):
        if self.proc.poll() is None:
            try:
                self.proc.stdin.write('{"cmd":"close"}\n'); self.proc.stdin.flush()
            except BrokenPipeError:
                pass
            try: self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.terminate()
                try: self.proc.wait(timeout=10)
                except subprocess.TimeoutExpired: self.proc.kill(); self.proc.wait()
        try: self.proc.stdin.close()
        except BrokenPipeError: pass
        self.proc.stdout.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for role in ('miner','builder','crafter'): p.add_argument('--'+role, type=Path, required=True, help='Adapter checkpoint/final directory')
    p.add_argument('--cases', type=Path, required=True, help='JSON list of {instruction_idx, seed}; keep development/test cases separate')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--env-python', default=sys.executable)
    p.add_argument('--config', default='easy_train')
    p.add_argument('--max-steps', type=int, default=512)
    p.add_argument('--max-length', type=int, default=2048)
    p.add_argument('--max-new-tokens', type=int, default=32)
    p.add_argument('--device', choices=['auto','cpu','cuda'], default='auto')
    p.add_argument('--quantize', action='store_true')
    p.add_argument('--gif', action='store_true', help='Save one GIF per episode with three agent views')
    p.add_argument('--gif-fps', type=float, default=3)
    p.add_argument('--sequence-role', choices=['MINER','BUILDER','CRAFTER'], action='append', default=[], help='Role using a sequence-trained adapter')
    p.add_argument('--sequence-turns', type=int, default=2, choices=[1, 2])
    p.add_argument('--sequence-max-length', type=int, default=4096)
    p.add_argument('--clear-history-for', choices=['MINER','BUILDER','CRAFTER'], action='append', default=[],
                   help='Ablation: hide selected_action_history from specified roles, keeping all other inputs unchanged')
    args = p.parse_args()
    cases = json.loads(args.cases.read_text())
    if not cases or args.max_steps <= 0 or not 0 < args.gif_fps <= 50: raise ValueError('Need cases and positive step and frame limits')
    keys = [(c['instruction_idx'], c['seed']) for c in cases]
    if len(set(keys)) != len(keys): raise ValueError('Duplicate evaluation case')
    if args.output.exists(): raise ValueError('Evaluation output must be new')
    if set(args.sequence_role) & set(args.clear_history_for): raise ValueError('Sequence and history ablation cannot target the same role')
    env = Environment(args.env_python, args.config)
    try:
        if any(type(i) is not int or type(s) is not int or not 0 <= i < len(env.ready['instructions']) or not 0 <= s < 2**32 for i,s in keys):
            raise ValueError('Invalid evaluation cases')
        for case in cases:
            ii = case['instruction_idx']
            actual_task = env.ready['tasks'][env.ready['instruction_to_task'][ii]]
            if case.get('task', actual_task) != actual_task or case.get('instruction_text', env.ready['instructions'][ii]) != env.ready['instructions'][ii]:
                raise ValueError('Cases do not match the selected environment catalogue')
        policy = ModelPolicy({r.upper():getattr(args,r) for r in ('miner','builder','crafter')}, device=args.device,
                             quantize=args.quantize, max_length=args.max_length, max_new_tokens=args.max_new_tokens,
                             role_max_lengths={r:args.sequence_max_length for r in args.sequence_role})
        for role,contract in policy.contracts.items():
            expected=contract['config'].get('sequence_context_turns',0)
            actual=args.sequence_turns if role in args.sequence_role else 0
            if expected != actual: raise ValueError(f'{role}: adapter requires {expected} sequence turns, evaluation requested {actual}')
        args.output.mkdir(parents=True)
        (args.output/'config.json').write_text(json.dumps({k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},indent=2))
        (args.output/'cases.json').write_text(json.dumps(cases, indent=2))
        if args.gif: (args.output/'gifs').mkdir()
        results = []; errors = Counter(); total_actions = 0
        with (args.output/'steps.jsonl').open('x') as log:
            for instruction, seed in keys:
                initial = env.request(cmd='reset', instruction_idx=instruction, seed=seed, render=args.gif)
                views = initial['views']; previous = {r:[] for r in ('MINER','BUILDER','CRAFTER')}
                success = False; done = False
                for step in range(args.max_steps):
                    model_views = model_views_for(views, set(args.clear_history_for))
                    model_views = add_sequence_context(model_views, previous, set(args.sequence_role), args.sequence_turns)
                    answers = [policy.act(v['role'], v['messages'], v['allowed_actions']) for v in model_views]
                    for answer in answers:
                        total_actions += 1
                        if answer['error']: errors[answer['error']] += 1
                    # Every agent acts on the SAME pre-step state, regardless of generation order.
                    result = env.request(cmd='step', actions=[a['action'] for a in answers], render=args.gif)
                    row = {'instruction_idx':instruction,'seed':seed,'step':step,'views':views,'answers':answers,
                           'success':result['success'],'done':result['done']}
                    if args.clear_history_for or args.sequence_role: row['model_views'] = model_views
                    log.write(json.dumps(row)+'\n'); log.flush()
                    for view,answer in zip(views,answers):
                        role=view['role']
                        if role in args.sequence_role:
                            previous[role].append((view['messages'][1], {'role':'assistant','content':f"<action>{answer['action']}</action>"}))
                            previous[role]=previous[role][-args.sequence_turns:]
                    success = result['success']; done = result['done']
                    if done: break
                    views = result['views']
                task = env.ready['tasks'][env.ready['instruction_to_task'][instruction]]
                record = {'instruction_idx':instruction,'seed':seed,'task':task,'success':success,'steps':step+1,'truncated':not done}
                if args.gif:
                    import re
                    safe_task = re.sub(r'[^A-Za-z0-9_-]+', '_', task)
                    name = f'{len(results):03d}_{safe_task}_i{instruction}_s{seed}.gif'
                    gif_path = (args.output/'gifs'/name).resolve()
                    gif_result = env.request(cmd='save_gif', path=str(gif_path), fps=args.gif_fps)
                    record['gif'] = 'gifs/'+name; record['gif_frames'] = gif_result['frames']
                results.append(record); print(json.dumps(record), flush=True)
                (args.output/'episodes.json').write_text(json.dumps(results,indent=2))
        by_task = defaultdict(list)
        for r in results: by_task[r['task']].append(r)
        sr = {t:sum(r['success'] for r in rows)/len(rows) for t,rows in by_task.items()}
        successful = [r['steps'] for r in results if r['success']]
        summary = {'episodes':len(results),'micro_sr':sum(r['success'] for r in results)/len(results),
                   'macro_sr':sum(sr.values())/len(sr),'task_sr':sr,'tasks_evaluated':len(sr),
                   'mean_success_steps':sum(successful)/len(successful) if successful else None,
                   'generated_actions':total_actions,'errors':dict(errors),'invalid_rate':sum(errors.values())/max(1,total_actions)}
        (args.output/'summary.json').write_text(json.dumps(summary,indent=2)); print(json.dumps(summary,indent=2))
    finally: env.close()


if __name__ == '__main__': main()
