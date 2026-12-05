#!/bin/bash
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"   # resolved from this file, no machine path
# DOES THE ACCURACY COST OF UNCLAMPING PERSIST WITH LONGER TRAINING?
#
# MEASURED, 1500 steps each, same recipe, ONE change (lens/runs/EVAL-R10.txt):
#   radius 1.0  Wh spectral radius 1.0000 | held-out 13.23% | free-running 5.81% | k=16 memory 4.730%
#   radius 0.9  Wh spectral radius 0.9000 | held-out 16.27% | free-running 5.00% | k=16 memory 0.878%
#   memory at k=16 is 5.4x better unclamped; teacher-forced accuracy is 3.04 points WORSE; free-running difference NOT RESOLVABLE (CI [-1.38, +3.00]).
#
# So the clamp IS the cause of the forgetting - that is now causal, not correlational - and it also costs accuracy. The question this arm asks is which of the two is a
# transient of training length. Both arms run 3000 steps, matched, same seed, same data order.
#
# PREDICTIONS, WRITTEN BEFORE THE RUN:
#   P1 at 3000 steps radius 1.0 keeps at least 3x the k=16 memory of radius 0.9
#   P2 the teacher-forced gap narrows below 1.5 points (i.e. most of the 3.04-point cost was under-training, not the radius)
#   P3 neither arm reaches the 10% memory gate
# FALSIFIER: if the accuracy gap stays at or above 2.5 points at 3000 steps, radius 1.0 costs accuracy permanently and the honest conclusion is that the memory/accuracy
# trade is real at this scale rather than a training-length artefact.
set -uo pipefail
cd "$ROOT" || exit 1
unset PYTHONPATH PYTHONHOME
env -u PYTHONPATH -u PYTHONHOME CK_PREFIX=scan11_r100 BATCH=32 STEPS=3000 TARGET_RADIUS=1.0 DEC_LAMBDA=0.5 \
  READOUT_NORM=1 LOG=lens/runs/SCAN11-R100-3K.txt taskset -c 0,1,2,3 nice -n 19 ionice -c3 \
  .venv-gpu/bin/python3 -u lens/scripts/train_scan9.py 2>&1 | tee -a /dev/null
