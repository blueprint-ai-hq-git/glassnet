#!/bin/bash
# PHASE 6.2 SELF-CLEANING, 3 paired seeds, on the signal the model already gives away (2026-11-21 12:10)
#
# WHY NOT THE HEAD: 6.1 measured the dedicated self-assessment head LOSING to plain max-softmax confidence - seed 0 head 0.8517 vs
# baseline 0.9418, seed 1 head 0.7850 vs 0.9384. A new tensor that cannot beat a free number is decoration, so cleaning uses the free
# signal. That is also the honest reading of "common sense": this model already ranks its right answers above its wrong ones at 0.94.
#
# THE TRAP: 20% of training answers are corrupted on purpose, so three arms bracket the question.
#   C_clean      uncorrupted answers       -> the ceiling
#   A_noisy      corrupted, no cleaning    -> the floor
#   B_selfclean  same corrupted data, drops the least reliable 25% of each batch -> does it recover the gap?
# A rule that kept everything would score exactly A, so the mechanism cannot pass by doing nothing.
#
# PREDICTIONS: P1 B recovers >= 50% of the C-A gap (3-seed mean). P2 B beats A by >= 3.0 points. P3 on CLEAN data, cleaning is within
#   1.0 point of plain - it must not throw away good data.
# FALSIFIER: B-A < 1.0 point -> self-cleaning does not work with this signal; 6.2 is reported FAILED, not tuned until it passes.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
RUN_TAG=${RUN_TAG:-$(date +%Y%m%d-%H%M)}
OUT=lens/runs/SELFCLEAN-${RUN_TAG}.txt
: >> "$OUT"
echo "=== self-cleaning, 3 paired seeds, task sum2fixed, 20% corrupted answers, $(date '+%F %T') ===" | tee -a "$OUT"
for S in 0 1 2; do
  LOG="lens/runs/chain_selfclean_s${S}_${RUN_TAG}.out"
  echo "--- seed $S ---" | tee -a "$OUT"
  env -u PYTHONPATH -u PYTHONHOME PYTHONPATH=. nice -n 19 ionice -c3 taskset -c 4,5 \
    .venv-gpu/bin/python3 -u lens/selfclean.py --steps 1500 --batch 32 --d 48 --layers 2 --heads 4 \
    --lr 0.02 --seed "$S" --noise 0.20 --task sum2fixed > "$LOG" 2>&1
  RC=$?
  if ! grep -q 'held-out clean accuracy' "$LOG"; then
    echo "  seed $S CRASHED rc=$RC - tail:" | tee -a "$OUT"; tail -6 "$LOG" | tee -a "$OUT"; continue
  fi
  grep -E '^C clean|^gap|^P1 |^P2 |FALSIFIER|OUTCOME' "$LOG" | tee -a "$OUT"
done
echo "--- P3 control: nothing to clean (clean data), seed 0 ---" | tee -a "$OUT"
env -u PYTHONPATH -u PYTHONHOME PYTHONPATH=. nice -n 19 ionice -c3 taskset -c 4,5 \
  .venv-gpu/bin/python3 -u lens/selfclean.py --steps 1500 --batch 32 --d 48 --layers 2 --heads 4 \
  --lr 0.02 --seed 0 --task sum2fixed --clean-data > lens/runs/chain_selfclean_p3_${RUN_TAG}.out 2>&1
grep -E '^C clean|^P3 |OUTCOME' lens/runs/chain_selfclean_p3_${RUN_TAG}.out | tee -a "$OUT"
echo "SELFCLEAN COMPLETE" | tee -a "$OUT"
