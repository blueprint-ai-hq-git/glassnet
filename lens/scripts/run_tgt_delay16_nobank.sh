#!/bin/bash
# CONTROL for the demand arm: the same 16-step target, with the memory bank switched OFF.
#
# WHY THIS EXISTS. glassnet-td16 trains with TGT_DELAY=16 and the 8-slot bank on. If its k=16 memory probe rises, that is NOT yet evidence that the BANK earned its keep: the recurrent
# weights (Wh) could absorb the demand on their own, and this project has already measured that Wh can carry some long-range memory (radius ladder 1.322 -> 8.511% across radius 0.9-1.10).
# The only way to attribute a rise to the bank is to train the identical demand with MEM_SLOTS=0 and compare at the same step.
#
# ONE variable differs from glassnet-td16: MEM_SLOTS 8 -> 0. Same base checkpoint, same budget, same target delay, same eval.
#
# PREDICTIONS, WRITTEN BEFORE THE RUN:
#   P1 with demand and no bank, k=16 memory still rises ABOVE the no-demand baseline of 1.312% - the recurrent path absorbs part of the demand
#   P2 the bank arm (td16) is HIGHER than this control at the same step - the bank earns its keep under demand
#   P3 this arm's own next-token held-out accuracy is not compared to earlier arms (different objective, same caveat as td16)
# FALSIFIER: this control reaches at least the bank arm's k=16 figure -> the bank did not earn its keep, demand is absorbed by Wh, and the memory channel should be dropped from the
#   recipe rather than tuned further. That is a negative result about the bank, and it would be the more useful answer.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
OUT=lens/runs/TGT-DELAY16-NOBANK.txt
: > "$OUT"
env -u PYTHONPATH -u PYTHONHOME CK_PREFIX=td16nb_r090 BATCH=32 STEPS=1000 TGT_DELAY=16 TARGET_RADIUS=0.9 DEC_LAMBDA=0.5 \
  READOUT_NORM=1 EVAL_CHUNKS=104 RESUME=lens/runs/chat/scan12_r090_6k_ep6000.npz MEM_SLOTS=0 \
  LOG="$OUT" taskset -c 4,5,6,7 nice -n 19 ionice -c3 \
  .venv-gpu/bin/python3 -u lens/scripts/train_scan9.py 2>&1 | tail -40
echo "TGT-DELAY16-NOBANK COMPLETE" | tee -a "$OUT"
