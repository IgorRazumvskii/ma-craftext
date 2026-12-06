#!/usr/bin/env python3
"""Audit all role files, source-scoped episode splits and conservative action feasibility."""
import argparse
import json
from pathlib import Path
from sft_records import ROLES, scan_role


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', action='append', type=Path, required=True)
    p.add_argument('--role', choices=ROLES, action='append')
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if args.output.exists(): raise ValueError('Audit output must be new')
    reports = {}; episodes = {}
    for role in args.role or ROLES:
        _, report = scan_role(args.data, role, episode_registry=episodes)
        reports[role] = report
        print(role, report['retained'], flush=True)
    with args.output.open('x') as f: json.dump(reports, f, indent=2)


if __name__ == '__main__': main()
