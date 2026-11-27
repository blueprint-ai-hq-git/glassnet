#!/bin/bash
# multiplication restructured: one 82-way class for (digit x multiplier-digit + carry) instead of a digit head plus a carry head.
# the diagnostic showed the old cell could not do the mod-10 wrap at all (35.93% at 2 digits even with the TRUE carry fed in).
# prediction 2x2/3x3/4x4 >= 95.00% (old: 8.40%); falsifier < 80.00%.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)" || exit 1
cd "$ROOT" || exit 1
unset PYTHONPATH PYTHONHOME
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/calc_mul2.py "${1:-12000}"
echo "CALC-MUL2 EXIT=$?"
