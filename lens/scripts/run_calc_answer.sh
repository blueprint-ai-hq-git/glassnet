#!/bin/bash
# the four verified cells used as one calculator, on the same held-out corpus statements the model scored 4.6% on.
# scope limits (multi-digit divisors, negative subtraction) are counted separately and NOT folded into the total.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)" || exit 1
cd "$ROOT" || exit 1
unset PYTHONPATH PYTHONHOME
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/calc_answer.py
echo "CALC-ANSWER EXIT=$?"
