#!/bin/bash
# The computation-path gate: does an explicit learned column cell compute addition, or memorise it?
# Train digits 0-6, test digits 7-9. A lookup table cannot pass; a carry rule can.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)" || exit 1
cd "$ROOT" || exit 1
unset PYTHONPATH PYTHONHOME
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/calc_add.py all "${1:-6000}"
echo "CALC EXIT=$?"
