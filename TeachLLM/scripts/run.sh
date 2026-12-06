#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${TEACHLLM_PYTHON:-$ROOT_DIR/.venv/bin/python}"
if [[ ! -x "$PYTHON_BIN" ]]; then PYTHON_BIN=python3; fi
MODE="${1:-help}"
if [[ $# -gt 0 ]]; then shift; fi
case "$MODE" in
  convert) SCRIPT=data/build_mappo_sft.py ;;
  split) SCRIPT=data/split_mappo_roles.py ;;
  audit) SCRIPT=data/audit_sft.py ;;
  train) SCRIPT=train/train_sft.py ;;
  eval-actions) SCRIPT=eval/evaluate_actions.py ;;
  make-cases) SCRIPT=eval/make_cases.py ;;
  rollout) SCRIPT=eval/evaluate.py ;;
  help|-h|--help)
    echo 'Usage: scripts/run.sh {convert|split|audit|train|eval-actions|make-cases|rollout} [arguments]'
    echo 'Use <command> --help. Override interpreter with TEACHLLM_PYTHON.'
    exit 0 ;;
  *) echo "Unknown command: $MODE" >&2; exit 2 ;;
esac
exec "$PYTHON_BIN" "$ROOT_DIR/$SCRIPT" "$@"
