#!/bin/bash
# subtraction gets its own borrow cell: gradients checked, trained on half the pairs, then composed to 3-6 digits it never saw.
# prediction >=95.00% on both; falsifier <80.00%. the model scored 0 of 46 on stated subtractions.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)" || exit 1
cd "$ROOT" || exit 1
unset PYTHONPATH PYTHONHOME
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/calc_sub.py "${1:-8000}"
echo "CALC-SUB EXIT=$?"
