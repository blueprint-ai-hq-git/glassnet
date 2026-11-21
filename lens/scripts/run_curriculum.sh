#!/bin/bash
# THE LAST CHEAP LEVER FOR SPEED: THE ORDER OF THE DATA (2026-11-21 20:02)
#
# EVERY OTHER CHEAP LEVER IS NOW MEASURED AND ELIMINATED:
#   loss weighting (focus on uncertainty)   held-out 100% -> 4.5% / 0.0%   HARMFUL
#   more compute passes (loop R=1/4/8)      0.0 points                     no effect
#   more data (600 -> 5000 pairs)           +6.11 points, bar missed
#   more capacity (allocation sweep)        +0.27 +- 0.31, unstable
# What has never been tested is whether the model learns faster when the EXAMPLES ARRIVE IN A BETTER ORDER - the one lever that costs
# nothing at all if it works.
#
# THREE ARMS, same data, same task, same optimiser; ONLY the sampling changes:
#   A_random      uniform (the baseline that reaches 100.0% today)
#   B_easy_first  no-carry pairs for the first third of training, then everything
#   C_hard_first  the reverse - included so that "order matters" is tested, not merely "this direction helps"
#
# PREDICTIONS, WRITTEN BEFORE THE RUN:
#   P1 easy-first reaches 90% token accuracy in >= 20% fewer steps than random (3-seed mean).
#   P2 easy-first gives up no final accuracy (within 1.0 point of random).
#   P3 order matters at all: easy-first and hard-first differ by >= 10 points of step reduction. If both move together, the schedule is not
#      doing anything and any single-arm "win" would be noise.
# FALSIFIER: easy-first is no better than random -> the data order is not where the speed is either, and the honest conclusion is that the
#   baseline (350-500 steps to 90% on this task) is already close to what this architecture gives, so a 10x claim needs a different
#   architecture rather than a different training trick.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
RUN_TAG=${RUN_TAG:-$(date +%Y%m%d-%H%M)}
OUT=lens/runs/CURRICULUM-${RUN_TAG}.txt
: >> "$OUT"
echo "=== curriculum vs random order, 3 seeds, $(date '+%F %T') ===" | tee -a "$OUT"
for S in 0 1 2; do
  LOG="lens/runs/chain_curr_s${S}_${RUN_TAG}.out"
  echo "--- seed $S ---" | tee -a "$OUT"
  env -u PYTHONPATH -u PYTHONHOME PYTHONPATH=. nice -n 19 ionice -c3 taskset -c 6,7 \
    .venv-gpu/bin/python3 -u lens/curriculum.py --steps 2500 --batch 32 --d 48 --layers 2 --heads 4 \
    --lr 0.02 --seed "$S" --n-eval 200 > "$LOG" 2>&1
  RC=$?
  if ! grep -q 'RESULT' "$LOG"; then
    echo "  seed $S CRASHED rc=$RC" | tee -a "$OUT"; tail -5 "$LOG" | tee -a "$OUT"; continue
  fi
  grep -E 'RESULT|steps to 90|final exact|^P1 |^P2 |^P3 |FALSIFIER|OUTCOME' "$LOG" | tee -a "$OUT"
done
echo "CURRICULUM COMPLETE" | tee -a "$OUT"
