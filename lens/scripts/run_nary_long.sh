#!/bin/bash
# THREE ADDENDS, RAISED BUDGET: BUDGET OR CAPACITY? (2026-11-21 20:16)
#
# THE FIRST TERNARY RUN SPLIT: seed 0 was fair (training token acc 96.9% -> 80.5% held-out exact) and seed 1 never converged (61.6% token
# acc -> 0.0%), so seed 1 has no verdict under the rule established tonight: an unconverged run says nothing about the architecture.
# Two explanations remain and the first run cannot separate them - BUDGET, or CAPACITY per written token (three inputs plus a carry that can
# reach 2 is a harder column rule for 67,740 parameters).
#
# ONE CHANGE: 12,000 steps instead of 6,000. Three seeds. Nothing else moves.
#
# PREDICTIONS, WRITTEN BEFORE THE RUN:
#   P1 convergence: all three seeds reach >= 99% training token accuracy. If they do, the earlier zeros were budget, full stop.
#   P2 accuracy: held-out >= 80% on the mean of the three seeds, matching the best valid run today.
# DISCRIMINATING FALSIFIER: training token accuracy plateauing below 95% at 12,000 steps means the ternary column is at THIS MODEL SIZE's
#   capacity limit - and the boundary of the claim is then stated as "binary addition and subtraction, plus partial ternary", with the
#   training curves as the evidence. No widening the model inside this run.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
RUN_TAG=${RUN_TAG:-$(date +%Y%m%d-%H%M)}
OUT=lens/runs/NARY-LONG-${RUN_TAG}.txt
: >> "$OUT"
echo "=== three addends, 12,000 steps, 3 seeds, $(date '+%F %T') ===" | tee -a "$OUT"
for S in 0 1 2; do
  LOG="lens/runs/chain_narylong_s${S}_${RUN_TAG}.out"
  echo "--- seed $S ---" | tee -a "$OUT"
  env -u PYTHONPATH -u PYTHONHOME PYTHONPATH=. nice -n 19 ionice -c3 taskset -c 6,7 \
    .venv-gpu/bin/python3 -u lens/carryN.py --op add --addends 3 --digits 3 --steps 12000 --batch 32 \
    --d 64 --layers 2 --heads 4 --lr 0.02 --seed "$S" --holdout 0.20 --n-eval 200 > "$LOG" 2>&1
  RC=$?
  if ! grep -q 'TRAIN pairs' "$LOG"; then
    echo "  seed $S CRASHED rc=$RC" | tee -a "$OUT"; tail -5 "$LOG" | tee -a "$OUT"; continue
  fi
  grep -E 'step 12000/' "$LOG" | tail -1 | tee -a "$OUT"
  grep -E 'TRAIN pairs|HELD-OUT pairs|OUTCOME' "$LOG" | tee -a "$OUT"
done
echo "NARY-LONG COMPLETE" | tee -a "$OUT"
