#!/bin/bash
# identical-item comparison: the verified cell on the same 2,000 stated sums the language model got 92/2000 = 4.6% on.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)" || exit 1
cd "$ROOT" || exit 1
unset PYTHONPATH PYTHONHOME
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/calc_on_probe.py
echo "PROBE-CELL EXIT=$?"
