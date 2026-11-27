#!/bin/bash
# division: left-to-right long division with a learned joint (quotient digit, remainder) cell, supervised on all 810 inputs.
# prediction truth table 810/810 and composed quotient+remainder >= 95.00%; falsifier < 80.00%.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)" || exit 1
cd "$ROOT" || exit 1
unset PYTHONPATH PYTHONHOME
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/calc_div.py "${1:-8000}"
echo "CALC-DIV EXIT=$?"
