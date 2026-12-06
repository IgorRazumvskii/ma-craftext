#!/usr/bin/env python3
"""JSONL environment subprocess: isolate JAX from the model's PyTorch/CUDA runtime."""
import argparse
import contextlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parent
MA = PROJECT/'MultyAgentCrafText/MA-Craftax'
sys.path[:0] = [str(ROOT/'data'), str(MA), str(MA/'craftax'), str(PROJECT/'CrafText')]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', default='easy_train')
    args = p.parse_args()
    os.environ.setdefault('JAX_PLATFORMS', 'cpu')
    os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
    protocol = sys.stdout
    with contextlib.redirect_stdout(sys.stderr):
        import jax
        import jax.numpy as jnp
        import numpy as np
        from build_mappo_sft import describe_obs, action_name
        from trajectory_io import read_layout
        from craftax_together_talens.envs.patterns_wrapper import CraftaxCoopSymbolicEnvWithMyWrapper
        from craftax_together_talens.envs.craftext_adapter import MultiAgentInstructionAdapter
        class TextOnlyEncoder:
            # LLM receives the instruction text. Embedding is discarded before inference;
            # retaining a dummy slot avoids loading an unused CUDA-only DistilBERT.
            def __init__(self, form_to_use=None): pass
            def encode(self, instructions): return np.zeros((len(instructions), 1), dtype=np.float32)
        env = MultiAgentInstructionAdapter(CraftaxCoopSymbolicEnvWithMyWrapper(),
            config_name=args.config, encode_model_class=TextOnlyEncoder)
        _, classes = read_layout(MA/'craftax/craftax_together_talens/constants.py')
        agents = list(env.agents)
        if len(agents) != 3: raise ValueError('The SFT contract requires three agents')
        texts = list(env.scenario_handler.scenario_data.instructions_list)
        task_ids = np.asarray(env.instruction_to_task_idx).reshape(-1).tolist()
        from sft_records import action_contract
        labels = {label: i for i, label in action_contract()[0].items()}
        system = (ROOT/'data/prompts/individual.txt').read_text().rstrip('\n')
        history = [[] for _ in agents]
        state = obs = rng = None; terminal = True; instruction = None
        def observe():
            views = []
            masks = env.env.get_avail_actions(state.env_state)
            for i, agent in enumerate(agents):
                raw = np.asarray(obs[agent])
                compact = int(np.prod(env.env.observation_space(agent).shape))
                if compact not in (8746, 8749) or len(raw) != compact + env.instruction_dim:
                    raise ValueError('Unsupported runtime observation dimensions')
                view = {'goal': texts[instruction], **describe_obs(raw[:compact], i, history[i][-5:], classes)}
                actual = {label for label, idx in labels.items() if bool(np.asarray(masks[agent])[idx])}
                if actual != set(view['allowed_actions']): raise ValueError('Runtime role mask differs from SFT contract')
                views.append({'role': view['role'], 'allowed_actions': view['allowed_actions'],
                    'messages': [{'role': 'system', 'content': system}, {'role': 'user', 'content': json.dumps(view, ensure_ascii=False, separators=(',', ':'))}]})
            return views
        def reply(data):
            protocol.write(json.dumps(data, ensure_ascii=False)+'\n'); protocol.flush()
        reply({'ok': True, 'event': 'ready', 'tasks': list(env.task_names), 'instructions': texts, 'instruction_to_task': task_ids})
        for line in sys.stdin:
            try:
                request = json.loads(line); command = request['cmd']
                if command == 'close': break
                if command == 'reset':
                    instruction = int(request['instruction_idx'])
                    if not 0 <= instruction < len(texts): raise ValueError('Invalid instruction_idx')
                    rng, key = jax.random.split(jax.random.PRNGKey(int(request['seed'])))
                    obs, state = env.reset(key, instruction_idx=instruction)
                    history = [[] for _ in agents]; terminal = False
                    reply({'ok': True, 'views': observe()})
                elif command == 'step':
                    if terminal: raise ValueError('Reset before stepping')
                    chosen = request['actions']
                    if len(chosen) != 3: raise ValueError('Expected three simultaneous actions')
                    before = observe()
                    if any(a not in v['allowed_actions'] for a,v in zip(chosen, before)): raise ValueError('Role-disallowed action')
                    actions = {agent: jnp.int32(labels[a]) for agent,a in zip(agents, chosen)}
                    rng, key = jax.random.split(rng)
                    obs, state, rewards, dones, info = env.step(key, state, actions)
                    for h,a in zip(history, chosen): h.append(a)
                    terminal = bool(np.asarray(dones['__all__']))
                    # Adapter auto-resets at terminal: success belongs to info, NOT returned state.
                    success = bool(np.asarray(info['user_info']['Instructions/instruction_done'])[0] > .5)
                    reply({'ok': True, 'done': terminal, 'success': success, 'views': [] if terminal else observe()})
                else: raise ValueError(f'Unknown command {command}')
            except Exception as exc:
                reply({'ok': False, 'error': f'{type(exc).__name__}: {exc}'})


if __name__ == '__main__': main()
