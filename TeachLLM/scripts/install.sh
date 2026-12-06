#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="${VENV_DIR:-$ROOT_DIR/.venv}"
QLORA=0
case "${1:-}" in
  --qlora) QLORA=1 ;;
  '') ;;
  *) echo 'Usage: scripts/install.sh [--qlora]'; exit 2 ;;
esac
python3 -m venv "$VENV_DIR"
"$VENV_DIR/bin/python" -m pip install -r "$ROOT_DIR/requirements.txt"
if [[ "$QLORA" -eq 1 ]]; then
  "$VENV_DIR/bin/python" -m pip install 'bitsandbytes>=0.45,<0.49'
fi
echo "Ready: $VENV_DIR/bin/python"
echo 'JAX/Craftax runs in its own existing environment; pass --env-python for rollouts.'
