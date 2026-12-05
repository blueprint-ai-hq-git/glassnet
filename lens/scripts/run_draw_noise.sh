#!/bin/bash
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"   # resolved from this file, no machine path
# HOW SMALL AN EFFECT CAN THIS INSTRUMENT EVER RESOLVE?
#
# The +0.50 window-bank delta was withdrawn because an independent re-score flipped its sign, and because seed-to-seed variance in the ARM is 4.25
# points. But there is a second, cheaper noise source that has never been measured: the window draw itself. A 104-window number is an estimate; two
# different draws of 104 windows from the same 1040-window space give two different numbers for the SAME checkpoint.
#
# This measures that directly: one checkpoint, several DRAW SEEDS, no training. The spread is the resolution floor for every future single-draw
# comparison at 104 windows. Any future claim smaller than this floor is unmeasurable at this protocol, full stop.
set -uo pipefail
cd "$ROOT" || exit 1
unset PYTHONPATH PYTHONHOME
CK=${CK:-lens/runs/chat/win3kwinoff_K0_ep3000.npz}
echo "=== draw-noise floor on $(basename "$CK"), 104 windows per draw, $(date '+%F %T') ===" | tee lens/runs/DRAW-NOISE.txt
for s in 4242 11 22 33 44; do
  line=$(env -u PYTHONPATH -u PYTHONHOME DRAW_SEED=$s EVAL_CHUNKS=104 nice -n 19 ionice -c3 taskset -c 8,9 \
    .venv-gpu/bin/python3 -u tools/eval_any.py "$CK" 2>&1 | grep -oE 'overall +[0-9.]+%' | tail -1)
  echo "draw_seed $s -> $line" | tee -a lens/runs/DRAW-NOISE.txt
done
echo "DRAW-NOISE COMPLETE" | tee -a lens/runs/DRAW-NOISE.txt
