#!/bin/bash
# Does 16-step recall on real text CLIMB with more training, or has it saturated near 8.7%?
#
# ESTABLISHED at the endpoint of the first pair (docs/history/DEMAND-MAKES-MEMORY.md, tools/eval_delayed.py, 6552 scored positions):
#   td16   (demand + bank)   delayed 8.67%  vs same-sample constant 6.59%   -> +2.08, ~6 SE above the trivial predictor
#   td16nb (demand, no bank) delayed 5.22%                                    -> BELOW the baseline
#   mem8sym (no demand, bank) delayed 7.02%                                   -> demand itself is worth +1.65
# Both arms ended at lr 0.0030 after their decay.
#
# THIS ARM: resume td16_r090_ep7000 and train 1500 more steps with lr re-warmed to 0.03. ONE variable changed - training length. The grader is tools/eval_delayed.py,
# NOT the next-token probe (that probe is the wrong instrument for a delayed-target arm; see the docs entry for why).
#
# PREDICTIONS, WRITTEN BEFORE THE RUN:
#   P1 delayed recall at the extended endpoint ABOVE 8.67% - the capability is still growing at 1000 steps
#   P2 above the same-sample constant baseline (6.59%) in any case, i.e. the result does not evaporate
#   P3 next-token accuracy does not collapse below 14% (the arm should not lose general ability while gaining delay)
# FALSIFIER: delayed recall at or below 8.67% -> this configuration has saturated near 8.7% and more training is not the lever; the next attempt would need more slots,
#   a longer window, or a curriculum rather than more steps. That is a closed answer, not a failure.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
OUT=lens/runs/TD16-EXTEND.txt
: > "$OUT"
env -u PYTHONPATH -u PYTHONHOME CK_PREFIX=td16x_r090 BATCH=32 STEPS=1500 TGT_DELAY=16 LR0=0.03 TARGET_RADIUS=0.9 DEC_LAMBDA=0.5 \
  READOUT_NORM=1 EVAL_CHUNKS=104 RESUME=lens/runs/chat/td16_r090_ep7000.npz MEM_SLOTS=8 MEM_SYM=1 \
  LOG="$OUT" taskset -c 0,1,2,3 nice -n 19 ionice -c3 \
  .venv-gpu/bin/python3 -u lens/scripts/train_scan9.py 2>&1 | tail -40
echo "--- grading on the arm's own task, not the next-token probe ---" | tee -a "$OUT"
env -u PYTHONPATH -u PYTHONHOME nice -n 19 ionice -c3 taskset -c 0 .venv-gpu/bin/python3 -u tools/eval_delayed.py \
  lens/runs/chat/td16_r090_ep7000.npz lens/runs/chat/td16x_r090_ep8500.npz 2>&1 | tail -4 | tee -a "$OUT"
echo "TD16-EXTEND COMPLETE" | tee -a "$OUT"
