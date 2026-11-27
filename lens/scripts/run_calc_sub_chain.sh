#!/bin/bash
# one variable changed against calc_sub.py: train on whole 2-5 column subtractions so the borrow bit has a loss at EVERY column.
# prediction composed 3-6 digit >= 95.00% (two-digit-trained cell: 66.14%); falsifier < 80.00%.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)" || exit 1
cd "$ROOT" || exit 1
unset PYTHONPATH PYTHONHOME
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/calc_sub_chain.py "${1:-12000}"
echo "SUB-CHAIN EXIT=$?"
