#!/usr/bin/env python3
"""Split individual MAPPO SFT JSONL by role, preserving trajectory splits."""
import argparse
from collections import Counter
from contextlib import ExitStack
import json
from pathlib import Path
from sft_records import validate_record


def split_roles(source, output):
    roles = ("MINER", "BUILDER", "CRAFTER")
    splits = ("train", "validation", "test")
    source = Path(source)
    output = Path(output)
    for split in splits:
        if not (source / f"{split}.jsonl").is_file():
            raise FileNotFoundError(source / f"{split}.jsonl")
    output.mkdir(parents=True, exist_ok=False)
    (output/"INCOMPLETE").write_text("Role split in progress; do not train until complete.\n")
    counts = Counter(); episodes = {}; seen = set()
    with ExitStack() as stack:
        outputs = {}
        for role in roles:
            directory = output / role.lower()
            directory.mkdir()
            for split in splits:
                outputs[role, split] = stack.enter_context((directory / f"{split}.jsonl").open("x", encoding="utf-8"))
        for split in splits:
            with (source / f"{split}.jsonl").open(encoding="utf-8") as rows:
                for line in rows:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    validate_record(row)
                    meta = row["metadata"]
                    tid = meta["trajectory_id"]
                    if tid in episodes and episodes[tid] != split:
                        raise ValueError(f"Trajectory {tid} crosses splits")
                    episodes[tid] = split
                    key = (tid, meta["step_id"], meta["agent_id"])
                    if key in seen: raise ValueError(f"Duplicate record {key}")
                    seen.add(key)
                    role = meta["role"]
                    if role not in roles:
                        raise ValueError(f"Unknown agent role: {role!r}")
                    outputs[role, split].write(line if line.endswith("\n") else line + "\n")
                    counts[role, split] += 1
    report = {role: {split: counts[role, split] for split in splits} for role in roles}
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (output/"INCOMPLETE").unlink()
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--individual", required=True, type=Path, help="Directory with train/validation/test JSONL")
    parser.add_argument("--output", required=True, type=Path, help="New output directory")
    args = parser.parse_args()
    print(json.dumps(split_roles(args.individual, args.output), indent=2))
