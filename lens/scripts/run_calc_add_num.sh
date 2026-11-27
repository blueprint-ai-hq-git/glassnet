#!/bin/bash
# ONE VARIABLE against lens/calc_add.py: one-hot digit -> scaled numeric digit (d/9), same data, split, loss, optimiser.
# PREDICTION unseen-digit exact >= 85.00% (one-hot scored 55.00%). FALSIFIER < 60.00% closes the representation hypothesis.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)" || exit 1
cd "$ROOT" || exit 1
unset PYTHONPATH PYTHONHOME
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/calc_add_num.py "${1:-6000}"
echo "CALC-NUM EXIT=$?"
