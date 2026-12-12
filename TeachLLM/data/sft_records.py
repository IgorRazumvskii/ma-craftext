"""Shared, strict contract for individual MAPPO/compatible heuristic SFT records."""
from __future__ import annotations

import hashlib
from functools import lru_cache
import json
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

ROLES = ('MINER', 'BUILDER', 'CRAFTER')
SPLITS = ('train', 'validation', 'test')
ACTION = re.compile(r'<action>([A-Z][A-Z_0-9]*)</action>')
VIEW_KEYS = set('goal id role facing health alive request inventory potions stats armor_tiers armor_enchantments status world observation teammates selected_action_history allowed_actions'.split())


def parse_action(text):
    match = ACTION.fullmatch(text.strip())
    return match[1] if match else None


@lru_cache(maxsize=1)
def action_contract():
    from build_mappo_sft import CRAFTAX, action_name, allowed, COMMON, BUILDER
    from trajectory_io import read_layout
    _, classes = read_layout(CRAFTAX/'craftax/craftax_together_talens/constants.py')
    labels = {i: action_name(i, classes['Action']) for i in set(COMMON + BUILDER + [54, 55])}
    return labels, {r: allowed(r, classes['Action']) for r in ROLES}


def validate_record(row, role=None):
    messages, meta = row['messages'], row['metadata']
    if len(messages) != 3 or [m['role'] for m in messages] != ['system', 'user', 'assistant']:
        raise ValueError('Expected exactly system/user/assistant messages')
    if not all(isinstance(m['content'], str) and m['content'] for m in messages):
        raise ValueError('Message contents must be nonempty strings')
    view = json.loads(messages[1]['content'])
    if set(view) != VIEW_KEYS:
        raise ValueError(f'Wrong observation contract; extra={set(view)-VIEW_KEYS}, missing={VIEW_KEYS-set(view)}')
    actual = meta['role']
    if actual not in ROLES or (role is not None and actual != role) or view['role'] != actual:
        raise ValueError('Role mismatch; CRAFTER is the dataset alias for WARRIOR')
    if meta['agent_id'] != ROLES.index(actual) or view['id'] != f"agent_{meta['agent_id']}":
        raise ValueError('Agent identity mismatch')
    for key in ('trajectory_id', 'step_id', 'agent_id', 'action_id', 'task_idx', 'instruction_idx'):
        if type(meta[key]) is not int or meta[key] < 0:
            raise ValueError(f'{key} must be a nonnegative integer')
    if meta['format_version'] != 'mappo_structured_v1' or not isinstance(meta['task_name'], str):
        raise ValueError('Unsupported metadata')
    if not isinstance(view['goal'], str) or not view['goal'].strip():
        raise ValueError('Missing goal')
    label = parse_action(messages[2]['content'])
    if label is None or label not in view['allowed_actions']:
        raise ValueError('Malformed answer or role-disallowed action')
    labels, masks = action_contract()
    if labels.get(meta['action_id']) != label:
        raise ValueError('action_id does not match the assistant label')
    mask = view['allowed_actions']
    if mask != masks[actual] and mask != [a for a in masks[actual] if a != 'REQUEST_SAPLING']:
        raise ValueError('Allowed actions differ from the environment role mask')
    if len(set(view['allowed_actions'])) != len(view['allowed_actions']):
        raise ValueError('Duplicate allowed actions')
    grid = [r.split() for r in view['observation']['terrain_rows']]
    if len(grid) != 9 or any(len(r) != 11 for r in grid):
        raise ValueError('Expected a 9x11 terrain grid')
    if not isinstance(view['selected_action_history'], list) or len(view['selected_action_history']) > 5:
        raise ValueError('Expected up to five proposed actions')
    return view, label


def ineffective_reason(view, action):
    """Conservative pre-action checks under current MA-Craftax rules; unknown != absent."""
    if not view['alive']:
        return 'dead'
    if view['status']['sleeping'] or view['status']['resting']:
        return 'sleeping_or_resting'
    inv = view['inventory']
    requirements = {
        'MAKE_WOOD_PICKAXE': {'wood': 1}, 'MAKE_WOOD_SWORD': {'wood': 1},
        'MAKE_STONE_PICKAXE': {'wood': 1, 'stone': 1}, 'MAKE_STONE_SWORD': {'wood': 1, 'stone': 1},
        'MAKE_IRON_PICKAXE': {'wood': 1, 'stone': 1, 'coal': 1, 'iron': 1},
        'MAKE_IRON_SWORD': {'wood': 1, 'stone': 1, 'coal': 1, 'iron': 1},
        'MAKE_DIAMOND_PICKAXE': {'wood': 1, 'diamond': 3}, 'MAKE_DIAMOND_SWORD': {'wood': 1, 'diamond': 2},
        'MAKE_IRON_ARMOUR': {'iron': 3, 'coal': 3}, 'MAKE_DIAMOND_ARMOUR': {'diamond': 3},
        'MAKE_ARROW': {'wood': 1, 'stone': 1}, 'MAKE_TORCH': {'wood': 1, 'coal': 1},
        'PLACE_TABLE': {'wood': 2}, 'PLACE_FURNACE': {'stone': 1}, 'PLACE_STONE': {'stone': 1},
        'PLACE_PLANT': {'sapling': 1}, 'PLACE_TORCH': {'torches': 1},
    }
    if any(inv[k] < n for k, n in requirements.get(action, {}).items()):
        return 'insufficient_materials'
    if action.startswith('MAKE_'):
        grid = [r.split() for r in view['observation']['terrain_rows']]
        near = [grid[4+y][5+x] for y in (-1, 0, 1) for x in (-1, 0, 1) if y or x]
        if 'unknown' not in near:
            if 'crafting_table' not in near:
                return 'craft_without_table'
            if action.startswith('MAKE_IRON_') and 'furnace' not in near:
                return 'iron_without_furnace'
        for kind in ('PICKAXE', 'SWORD'):
            if action.endswith('_'+kind):
                tier = ('WOOD', 'STONE', 'IRON', 'DIAMOND').index(action.split('_')[1]) + 1
                if inv[kind.lower()+'_tier'] >= tier:
                    return 'tool_not_upgrade'
    if action == 'ASCEND' and view['world']['dungeon_level'] == 0:
        return 'ascend_on_surface'
    if view['role'] == 'CRAFTER' and action.startswith('GIVE_TO_') and inv['arrows'] == inv['torches'] == 0:
        return 'warrior_give_empty'
    # No current request is NOT proof of failure: teammates act simultaneously.
    return None


def resolve_files(inputs, role):
    """Each --data directory is one source; also accepts the existing mix_manifest.json."""
    result = []
    used = set()
    for input_index, item in enumerate(inputs):
        root = Path(item).expanduser().resolve()
        if root.is_file():
            manifest = json.loads(root.read_text())
            for split in SPLITS:
                for source_index, name in enumerate(manifest['roles'][role][split]['files']):
                    path = Path(name).expanduser()
                    if not path.is_absolute(): path = root.parent / path
                    result.append((f'{input_index}:{source_index}', split, path.resolve()))
        else:
            directory = root / role.lower()
            if not directory.is_dir(): directory = root / 'roles' / role.lower()
            if not directory.is_dir(): raise ValueError(f'No {role} directory under {root}')
            result.extend((f'{input_index}:0', split, directory / f'{split}.jsonl') for split in SPLITS)
    for _, _, path in result:
        if not path.is_file(): raise FileNotFoundError(path)
        if any((parent/'INCOMPLETE').exists() for parent in (path.parent, path.parent.parent, path.parent.parent.parent)):
            raise ValueError(f'Incomplete export: {path}')
        if path in used: raise ValueError(f'Dataset file listed twice: {path}')
        used.add(path)
    return result


@dataclass(frozen=True)
class Entry:
    path: Path
    offset: int
    source: str
    task: str


def read_entry(entry):
    with entry.path.open('rb') as f:
        f.seek(entry.offset)
        return json.loads(f.readline())


def scan_role(inputs, role, *, drop_ineffective=True, episode_registry=None):
    """Scan all splits before sampling; test is inspected only for contract/leakage checks."""
    entries = {s: [] for s in SPLITS}
    episodes = episode_registry if episode_registry is not None else {}
    seen, world_splits = set(), {}
    counts, excluded, actions = Counter(), Counter(), Counter()
    files = []; system = None
    for source, split, path in resolve_files(inputs, role):
        digest = hashlib.sha256(); rows = 0
        with path.open('rb') as f:
            while True:
                offset = f.tell(); raw = f.readline()
                if not raw: break
                digest.update(raw)
                if not raw.strip(): continue
                rows += 1
                try:
                    row = json.loads(raw); view, label = validate_record(row, role); meta = row['metadata']
                    prompt = row['messages'][0]['content']
                    if system is None: system = prompt
                    if prompt != system: raise ValueError('Sources use different system prompts')
                    ep = (source, meta['trajectory_id'])
                    description = (split, meta['task_name'], view['goal'])
                    if ep in episodes and episodes[ep] != description:
                        raise ValueError('Episode crosses splits or changes its goal')
                    episodes[ep] = description
                    key = (*ep, meta['step_id'])
                    if key in seen: raise ValueError('Duplicate agent/episode/step')
                    seen.add(key)
                    world = meta.get('world_seed', meta.get('episode_seed'))
                    if world is not None:
                        if world in world_splits and world_splits[world] != split:
                            raise ValueError('World seed crosses splits')
                        world_splits[world] = split
                    reason = ineffective_reason(view, label)
                    counts[f'{source}/{split}'] += 1
                    if reason: excluded[f'{source}/{split}/{reason}'] += 1
                    if reason and drop_ineffective: continue
                    entries[split].append(Entry(path, offset, source, meta['task_name']))
                    actions[f'{split}/{label}'] += 1
                except (KeyError, TypeError, ValueError, IndexError) as exc:
                    raise ValueError(f'{path}:{rows}: {exc}') from exc
        files.append({'source': source, 'split': split, 'path': str(path), 'rows': rows, 'sha256': digest.hexdigest()})
    return entries, {'role': role, 'files': files, 'rows': dict(counts), 'ineffective': dict(excluded),
                     'retained': {k: len(v) for k,v in entries.items()}, 'actions': dict(actions),
                     'episodes': len(episodes), 'system_prompt': system,
                     'world_seed_coverage_note': 'Missing seeds (including separate sidecars) are not verified; episode IDs are source-scoped.'}


def select_entries(entries, limit, seed, balance_tasks=False):
    if limit < 0: raise ValueError('Sample limit must be nonnegative')
    rng = random.Random(seed)
    if not limit or limit >= len(entries):
        result = list(entries); rng.shuffle(result); return result
    if not balance_tasks: return rng.sample(entries, limit)
    groups = defaultdict(list)
    for entry in entries: groups[entry.task].append(entry)
    for group in groups.values(): rng.shuffle(group)
    result = []; keys = sorted(groups)
    while len(result) < limit:
        rng.shuffle(keys)
        keys = [k for k in keys if groups[k]]
        for k in keys:
            result.append(groups[k].pop())
            if len(result) == limit: break
    return result


def encode_record(tokenizer, row, max_length):
    """Mask the exact inference prefix. Never truncate either the state or the answer."""
    messages = row['messages']
    prefix = tokenizer.apply_chat_template(messages[:-1], tokenize=True, add_generation_prompt=True)
    full = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=False)
    if full[:len(prefix)] != prefix or len(full) <= len(prefix):
        raise ValueError('Chat template is not prefix-compatible; cannot safely mask assistant loss')
    if len(full) > max_length:
        raise ValueError(f'Example needs {len(full)} tokens, max_length={max_length}; increase context or explicitly rebuild inputs')
    return {'input_ids': full, 'attention_mask': [1]*len(full),
            'labels': [-100]*len(prefix) + full[len(prefix):]}
