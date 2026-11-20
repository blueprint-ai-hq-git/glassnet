#!/bin/bash
# THE EROSION QUESTION, ASKED PROPERLY. Yesterday's td16x extension resumed from td16 ep7000 and - because of the resume bug fixed today - silently
# re-initialised the memory bank it was supposed to continue. So "more training erodes the middle band" was measured on a bank that had just been
# reset to random, not on a bank that kept training. This repeats the extension with the fix, so the bank genuinely continues.
#
# ONE variable differs from td16x: the resume now restores mem_Wq / mem_Wk / mem_Wo / mem_decay instead of re-initialising them.
#
# PREDICTIONS, WRITTEN BEFORE THE RUN:
#   P1 the middle band at ep8500 does NOT collapse the way the broken extension did (16.29% low-N -> 0.59% low-N). With the bank preserved it should
#      stay within ~2 points of the ep7000 high-N value (0.43%) or improve
#   P2 the frequent band stays flat, as it did in every previous arm
#   P3 the tail stays at zero of ~8727 (true rate < 0.034%)
# FALSIFIER for the confound explanation: if the FIXED extension still collapses the middle band, then the erosion was real and not an artefact of the
#   reset - in that case yesterday's conclusion stands and today's explanation is wrong.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
OUT=lens/runs/TD16-EXTEND-FIXED.txt
: > "$OUT"
echo "=== delay-16 extension with a PRESERVED memory bank, $(date '+%F %T') ===" | tee -a "$OUT"
env -u PYTHONPATH -u PYTHONHOME CK_PREFIX=td16xf_r090 BATCH=32 STEPS=1500 TGT_DELAY=16 LR0=0.03 TARGET_RADIUS=0.9 DEC_LAMBDA=0.5 \
  READOUT_NORM=1 EVAL_CHUNKS=104 RESUME=lens/runs/chat/td16_r090_ep7000.npz MEM_SLOTS=8 MEM_SYM=1 \
  SCHED_START=7000 SCHED_TOTAL=8500 LOG="$OUT" taskset -c 8,9,10,11 nice -n 19 ionice -c3 \
  .venv-gpu/bin/python3 -u lens/scripts/train_scan9.py 2>&1 | grep -E 'RESUME|rng state|step (7|8)[0-9]{2}5/8500 loss|step 8500/8500|checkpoint|HELD-OUT|CAN IT TALK|^  H:' | tail -30
echo "--- grading ep8500: pooled AND the frequency bands ---" | tee -a "$OUT"
env -u PYTHONPATH -u PYTHONHOME DELAY=16 EVAL_CHUNKS=1040 nice -n 19 ionice -c3 taskset -c 8 \
  .venv-gpu/bin/python3 -u tools/eval_delayed_split.py lens/runs/chat/td16xf_r090_ep8500.npz 2>&1 | tail -8 | tee -a "$OUT"
echo "TD16-EXTEND-FIXED COMPLETE" | tee -a "$OUT"
