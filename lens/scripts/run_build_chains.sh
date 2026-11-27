#!/bin/bash
# build the expression-formation target from the repaired corpus, and prove it terminates on the graded answer.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)" || exit 1
cd "$ROOT" || exit 1
unset PYTHONPATH PYTHONHOME
export OMP_NUM_THREADS=2
nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/build_chain_data.py
echo "CHAINDATA EXIT=$?"
