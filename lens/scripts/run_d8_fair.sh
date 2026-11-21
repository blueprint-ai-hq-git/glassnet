#!/bin/bash
# 8-DIGIT ADDITION, FAIR BUDGET (2026-11-21 19:35)
#
# THE FIRST 8-DIGIT ATTEMPT IS RECORDED AS INVALID-AS-A-BOUNDARY, and the reason is a budget choice of mine: it got 4,000 steps against
# 6,000 for the 3- and 5-digit arms, on a task with 16 written tokens, a chain of 8 intermediates and a 36-token context. Its own TRAINING
# token accuracy peaked at 67.5%, where every arm that succeeded reached 100.0% - a model that cannot reproduce its own training data has
# not failed at generalisation, it has failed to converge. The output was structurally right with wrong digits, so it was not the
# decode-offset bug either.
#
# THIS RUN changes ONE thing: 10,000 steps. Same task, same model width, same data pipeline, same seeds policy.
#
# PREDICTIONS, WRITTEN BEFORE THE RUN:
#   P1 it converges this time: >= 80% exact on TRAIN-sample pairs.
#   P2 if P1 holds: >= 50% exact on 2,000 HELD-OUT pairs, which means serialisation scales to 8 digits / a 7-intermediate chain.
# FALSIFIER (honest version): if TRAINING accuracy again plateaus below 90% at 10,000 steps, the limit is capacity per written token at
#   this model size, not the serialisation idea - stated as the boundary with the training curve as the evidence.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
RUN_TAG=${RUN_TAG:-$(date +%Y%m%d-%H%M)}
OUT=lens/runs/D8-FAIR-${RUN_TAG}.txt
: >> "$OUT"
echo "=== 8-digit addition, fair budget (10,000 steps), $(date '+%F %T') ===" | tee -a "$OUT"
LOG="lens/runs/chain_d8fair_${RUN_TAG}.out"
env -u PYTHONPATH -u PYTHONHOME PYTHONPATH=. nice -n 19 ionice -c3 taskset -c 6,7 \
  .venv-gpu/bin/python3 -u lens/carryN.py --op add --digits 8 --steps 10000 --batch 32 \
  --d 64 --layers 2 --heads 4 --lr 0.02 --seed 0 --holdout 0.20 --n-eval 200 > "$LOG" 2>&1
RC=$?
if ! grep -q 'TRAIN pairs' "$LOG"; then
  echo "  CRASHED rc=$RC" | tee -a "$OUT"; tail -6 "$LOG" | tee -a "$OUT"; exit 1
fi
grep -E 'step [0-9]+/10000' "$LOG" | tail -3 | tee -a "$OUT"
grep -E 'TRAIN pairs|HELD-OUT pairs|^P1 |^P2 |FALSIFIER|OUTCOME' "$LOG" | tee -a "$OUT"
echo "D8-FAIR COMPLETE" | tee -a "$OUT"
