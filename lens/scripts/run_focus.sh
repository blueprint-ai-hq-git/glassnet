#!/bin/bash
# DOES FOCUSING ON UNCERTAINTY MAKE IT LEARN FASTER? The "10x" ask, as a number (2026-11-21 20:00)
#
# THE LEVER: today's self-assessment measurement showed the model ranks its own correct answers above wrong ones at 0.93 AUROC from
# plain max-softmax confidence, for zero extra parameters. So "knows what is important" already exists - it is the model's own uncertainty.
# This run asks whether USING it in the loss buys speed, which is what a 10x claim has to show.
#
# ARMS (same data, same seed, same everything else):
#   A_uniform  every supervised token counts the same
#   B_focus    each token weighted by (1 - p_max)^gamma, renormalised to mean 1, so the total loss scale is unchanged
#
# THE TASK is two-digit addition with carry as [units][carry][tens] - measured at 100.0% today, so the arms differ only in step count.
# The weighted-loss gradient was certified against finite differences before launch: worst relative 1.348e-07, and the unweighted path
# still passes its own check at 6.635e-10.
#
# PREDICTIONS: P1 focus reaches 90% token accuracy in >= 20% fewer steps (2-seed mean). P2 final held-out exact accuracy within 1.0 point.
# FALSIFIER: focus needs the same or more steps -> uncertainty focusing does not speed learning here, the 10x goal gets NO support from this
#   lever, and speed must come from somewhere else (data ordering / curriculum), not the loss.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
RUN_TAG=${RUN_TAG:-$(date +%Y%m%d-%H%M)}
OUT=lens/runs/FOCUS-${RUN_TAG}.txt
: >> "$OUT"
echo "=== focus-on-uncertainty vs uniform, 2 seeds, $(date '+%F %T') ===" | tee -a "$OUT"
for S in 0 1; do
  LOG="lens/runs/chain_focus_s${S}_${RUN_TAG}.out"
  echo "--- seed $S ---" | tee -a "$OUT"
  env -u PYTHONPATH -u PYTHONHOME PYTHONPATH=. nice -n 19 ionice -c3 taskset -c 6,7 \
    .venv-gpu/bin/python3 -u lens/focus.py --steps 2500 --batch 32 --d 48 --layers 2 --heads 4 \
    --lr 0.02 --gamma 1.0 --seed "$S" --n-eval 200 > "$LOG" 2>&1
  RC=$?
  if ! grep -q 'RESULT' "$LOG"; then
    echo "  seed $S CRASHED rc=$RC" | tee -a "$OUT"; tail -5 "$LOG" | tee -a "$OUT"; continue
  fi
  grep -E 'RESULT|steps to 90|final exact|^P1 |^P2 |FALSIFIER|OUTCOME' "$LOG" | tee -a "$OUT"
done
echo "FOCUS COMPLETE" | tee -a "$OUT"
