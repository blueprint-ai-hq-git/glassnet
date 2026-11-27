#!/bin/bash
# multiplication: learned one-digit multiplier cell (ten-way carry class, chained from its OWN argmax at train and test),
# composed with the already-verified addition cell for the partial-product sum.
# prediction 2x2, 3x3, 4x4 >= 95.00% exact; falsifier < 80.00%.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)" || exit 1
cd "$ROOT" || exit 1
unset PYTHONPATH PYTHONHOME
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/calc_mul.py "${1:-12000}"
echo "CALC-MUL EXIT=$?"
