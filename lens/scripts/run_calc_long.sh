#!/bin/bash
# Does the verified 2-digit cell compose to 3-6 digit addition it was never trained on? A table cannot; a carry rule can.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)" || exit 1
cd "$ROOT" || exit 1
unset PYTHONPATH PYTHONHOME
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/calc_long.py
echo "CALC-LONG EXIT=$?"
