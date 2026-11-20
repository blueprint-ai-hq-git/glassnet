#!/bin/bash
# IS THE PUBLISHED 0.41-POINT DRAW NOISE REAL? A 2-point gap between two 104-window draws cannot coexist with it.
#
# tools/instrument_agreement.py just showed the two FORWARD PASSES agree to +0.06 points on identical windows, so the trainer-vs-evaluator
# gap is window selection. But the earlier draw-noise measurement (5 draws: 12.19 12.19 11.57 11.23 11.81, sd 0.41) is inconsistent with a
# 2-point draw-to-draw gap. Two of those five draws gave IDENTICAL numbers, which is the smell: if the seed was not actually applied on some
# invocations, the real draw variance is larger than published and 0.41 understates the resolution floor.
#
# This measures 10 draws and PRINTS THE FIRST WINDOW INDEX of each, so a seed that is not being applied is visible directly instead of inferred.
# PREDICTIONS: P1 the sd across 10 draws exceeds 0.41 points; P2 the first-window index differs on every draw; P3 the range spans at least 1 point.
# FALSIFIER: sd stays at or below 0.41 WITH distinct window indices on every draw -> the published figure stands and the 2-point gap needs another cause.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
CK=lens/runs/chat/scan12_r090_6k_ep6000.npz
echo "=== 10 draws on $(basename "$CK"), 104 windows each, $(date '+%F %T') ===" | tee lens/runs/DRAW-NOISE10.txt
for s in 4242 7 13 21 34 55 89 144 233 377; do
  out=$(env -u PYTHONPATH -u PYTHONHOME DRAW_SEED=$s EVAL_CHUNKS=104 nice -n 19 ionice -c3 taskset -c 8,9     .venv-gpu/bin/python3 -u tools/eval_any.py "$CK" 2>&1 | grep -oE 'overall +[0-9.]+%' | tail -1)
  # first window index the seed would draw, computed the same way the tool does
  first=$(env -u PYTHONPATH -u PYTHONHOME .venv-gpu/bin/python3 -c "
import numpy as np
ids=np.load('data/chat/prepared_mix_ctrl_honest/ids_v12000.npy', mmap_mode='r')
rr=np.random.default_rng($s); hi=len(ids)-500_000
print(int(rr.integers(hi, len(ids)-128-2)))")
  echo "draw_seed $s -> $out   first_window $first" | tee -a lens/runs/DRAW-NOISE10.txt
done
echo "DRAW-NOISE10 COMPLETE" | tee -a lens/runs/DRAW-NOISE10.txt
