#!/bin/bash
# L7 COMPUTATION CARRIER: does a LOOP supply the missing computation? (2026-11-21 14:35)
#
# THE DIAGNOSIS (clean instrument, lens/runs/LADDER-FIXED-r1.txt): copy1 100.0% | copylast 100.0% | copyfirst 100.0% | max2 100.0% |
# sum2fixed 2.0% | sum2 6.0%. Everything that selects, copies or compares is perfect; anything that must ADD is below the 10% chance line,
# on the same model and the same training.
#
# THE MECHANISM (lens/loopthink.py): apply the SAME certified block R times before answering. Weight-shared, so a loop adds ZERO
# parameters - the parameter count is identical at every R, which makes "more computation" separable from "more capacity" for the first
# time in this project. R=1 is exactly today's model, so it is a true control.
#
# CERTIFIED BEFORE LAUNCH: finite differences at R=3 give worst relative 2.141e-07 across A, B, P, lnf_scale, blk_Wq, blk_W1 (the
# shared-weight gradient is the SUM over every application, which is the step that is easy to omit), and isolation at R=3 prints exactly
# 0.000e+00.
#
# PREDICTIONS, WRITTEN BEFORE THE RUN:
#   P1 control: R=1 on sum2fixed reproduces the measured 2.0% (+-3), so the comparison is honest.
#   P2 the loop supplies computation: R=4 or R=8 reaches >= 50% on sum2fixed.
#   P3 it costs nothing that works: copy1 stays >= 90% at R=4 and R=8.
# FALSIFIER: every R stays <= 10% on sum2fixed -> repeating the same block does NOT supply computation, L7 FAILS, and the next attempt is
#   serialising the computation into emitted tokens (a scratchpad), NOT a bigger loop.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
RUN_TAG=${RUN_TAG:-$(date +%Y%m%d-%H%M)}
OUT=lens/runs/LOOPTHINK-${RUN_TAG}.txt
: >> "$OUT"
echo "=== L7 loop sweep: does repeated application of the same block supply computation? $(date '+%F %T') ===" | tee -a "$OUT"
run_arm() {  # task R seed
  local TASK=$1 R=$2 SEED=$3
  local LOG="lens/runs/chain_loop_${TASK}_R${R}_s${SEED}_${RUN_TAG}.out"
  echo "--- $TASK R=$R seed $SEED ---" | tee -a "$OUT"
  env -u PYTHONPATH -u PYTHONHOME PYTHONPATH=. nice -n 19 ionice -c3 taskset -c 6,7 \
    .venv-gpu/bin/python3 -u lens/loopthink.py --task "$TASK" --R "$R" --steps 1500 --batch 32 \
    --d 32 --heads 2 --lr 0.02 --seed "$SEED" > "$LOG" 2>&1
  local RC=$?
  if ! grep -q 'ANSWER ACCURACY' "$LOG"; then
    echo "  CRASHED rc=$RC" | tee -a "$OUT"; tail -5 "$LOG" | tee -a "$OUT"; return
  fi
  grep -E '^ANSWER ACCURACY|^OUTCOME' "$LOG" | tee -a "$OUT"
}
run_arm sum2fixed 1 0
run_arm sum2fixed 4 0
run_arm sum2fixed 8 0
run_arm copy1     4 0
run_arm copy1     8 0
run_arm sum2      4 0
echo "LOOPTHINK COMPLETE" | tee -a "$OUT"
