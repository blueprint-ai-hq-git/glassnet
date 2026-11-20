#!/bin/bash
# Finish td4x from where the shutdown left it: ep8000 -> ep8500, 500 steps, then grade it.
# The original runner starts at ep7000, so relaunching it as-is would redo 1000 steps. The trainer records START_STEP in the checkpoint's
# __meta__ and STEPS counts steps run NOW, so RESUME=ep8000 + STEPS=500 lands exactly on ep8500 and the suffix stays 8500.
# Predictions are unchanged from the arm's own script (tail off zero, mid band up); nothing about the task is different, only the resume point.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
OUT=lens/runs/TD4-RESUME8000-FIXED2.txt
: > "$OUT"
env -u PYTHONPATH -u PYTHONHOME CK_PREFIX=td4x_r090 BATCH=32 STEPS=500 TGT_DELAY=4 LR0=0.03 TARGET_RADIUS=0.9 DEC_LAMBDA=0.5 \
  READOUT_NORM=1 EVAL_CHUNKS=104 RESUME=lens/runs/chat/td4x_r090_ep8000.npz MEM_SLOTS=8 MEM_SYM=1 \
  SCHED_START=7000 SCHED_TOTAL=8500 \
  LOG="$OUT" taskset -c 8,9,10,11 nice -n 19 ionice -c3 \
  .venv-gpu/bin/python3 -u lens/scripts/train_scan9.py 2>&1 | tail -20
echo "--- grading the finished extension: pooled AND the frequency bands, tail decides ---" | tee -a "$OUT"
env -u PYTHONPATH -u PYTHONHOME DELAY=4 EVAL_CHUNKS=1040 nice -n 19 ionice -c3 taskset -c 8 \
  .venv-gpu/bin/python3 -u tools/eval_delayed_split.py lens/runs/chat/td4x_r090_ep8500.npz 2>&1 | tail -8 | tee -a "$OUT"
echo "TD4-RESUME8000 COMPLETE" | tee -a "$OUT"
