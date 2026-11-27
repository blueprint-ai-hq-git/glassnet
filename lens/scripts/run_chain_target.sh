#!/bin/bash
# characterise the training target before writing any trainer: are the repaired computation chains clean and verifiable?
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)" || exit 1
cd "$ROOT" || exit 1
unset PYTHONPATH PYTHONHOME
export OMP_NUM_THREADS=2
nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/chain_target.py
echo "CHAIN EXIT=$?"
