#!/bin/bash
# DOSE-RESPONSE: the same demand training at a 4-step delay instead of 16.
#
# WHY THIS IS THE RIGHT NEXT ARM. demand + bank reached 8.67% delayed recall at a 16-step delay, against a 6.59% same-sample constant baseline (docs/history/DEMAND-MAKES-MEMORY.md).
# If that number measures MEMORY, a shorter delay must be EASIER - 4 steps is well inside what this architecture's recurrent state can carry, and the no-demand probes showed
# k=1 at 36.14% and k=4 at 5.86% for the banked arm. If 4 steps scores no better than 16, then the 8.67% is not coming from delay length at all, and the "demand" story
# needs rethinking before anything else is built on it.
#
# ONE variable differs from td16: TGT_DELAY 16 -> 4. Same base checkpoint, same budget, same bank, same eval tool.
#
# PREDICTIONS, WRITTEN BEFORE THE RUN:
#   P1 delayed accuracy at delay 4 is ABOVE the 8.67% measured at delay 16 - the capability is delay-dependent
#   P2 above the same-sample constant baseline (~6.6%, recomputed by the tool per sample)
#   P3 next-token accuracy stays at or above 16% (no collapse of general ability)
# FALSIFIER: delay-4 accuracy at or below 8.67% -> NO dose-response. The gain is not a function of how far back the target is, so it is not delay memory and the
#   explanation has to be something else (a frequency-side-effect of the shifted target). That would invalidate the interpretation in DEMAND-MAKES-MEMORY.md and
#   the correction goes on the page.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
OUT=lens/runs/TD4-DOSE.txt
: > "$OUT"
env -u PYTHONPATH -u PYTHONHOME CK_PREFIX=td4_r090 BATCH=32 STEPS=1000 TGT_DELAY=4 LR0=0.03 TARGET_RADIUS=0.9 DEC_LAMBDA=0.5 \
  READOUT_NORM=1 EVAL_CHUNKS=104 RESUME=lens/runs/chat/scan12_r090_6k_ep6000.npz MEM_SLOTS=8 MEM_SYM=1 \
  LOG="$OUT" taskset -c 8,9,10,11 nice -n 19 ionice -c3 \
  .venv-gpu/bin/python3 -u lens/scripts/train_scan9.py 2>&1 | tail -30
echo "--- grading at DELAY=4 on the arm's own task ---" | tee -a "$OUT"
env -u PYTHONPATH -u PYTHONHOME DELAY=4 nice -n 19 ionice -c3 taskset -c 8 .venv-gpu/bin/python3 -u tools/eval_delayed.py \
  lens/runs/chat/td4_r090_ep7000.npz 2>&1 | tail -3 | tee -a "$OUT"
echo "TD4-DOSE COMPLETE" | tee -a "$OUT"
