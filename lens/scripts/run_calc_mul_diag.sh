#!/bin/bash
# measure-only: where does the multiplier cell actually fail? trains nothing.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)" || exit 1
cd "$ROOT" || exit 1
unset PYTHONPATH PYTHONHOME
nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/calc_mul_diag.py
echo "DIAG EXIT=$?"
