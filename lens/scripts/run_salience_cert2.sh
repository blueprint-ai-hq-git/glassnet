#!/bin/bash
# L3 SALIENCE CERTIFICATE, second attempt: MORE TRAINING so the instrument is valid (2026-11-21 12:45)
#
# WHAT THE FIRST ATTEMPT TAUGHT: all three arms returned INVALID_INSTRUMENT because the model answered the max2 probe at only 88.0% and
# 60.0% (and whatever seed 0 did), below the 90% bar this script sets for itself. The layer's numbers were printed but NO VERDICT was
# issued, which is exactly the behaviour that was asked for: no verdict from a broken instrument.
#
# THE FIX IS NOT A LOWER BAR. Lowering the accuracy threshold so the certificate can print would be tuning the gate until it passes, which
# this project has banned. The probe is learnable - max2 hit 92.0% in the ladder - so the honest fix is to train until it is learned
# reliably: 5000 steps instead of 2000, and the run still refuses if accuracy lands below 90%.
#
# PREDICTIONS (unchanged from the first attempt, because the question has not changed):
#   P1 AUROC >= 0.90 against ablation-derived top-2 positions. P2 beats the free hidden-norm baseline by >= +0.02.
#   P3 Spearman >= 0.50 between predicted importance and measured ablation effect.
# FALSIFIER: AUROC < 0.70 -> L3 FAILED. Any arm below 90% probe accuracy -> INVALID, no verdict, and the layer stays UNCERTIFIED.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
RUN_TAG=${RUN_TAG:-$(date +%Y%m%d-%H%M)}
OUT=lens/runs/SALIENCE-CERT2-${RUN_TAG}.txt
: >> "$OUT"
echo "=== L3 certificate, max2, 5000 steps, 3 seeds, $(date '+%F %T') ===" | tee -a "$OUT"
for S in 0 1 2; do
  LOG="lens/runs/chain_salcert2_s${S}_${RUN_TAG}.out"
  echo "--- seed $S ---" | tee -a "$OUT"
  env -u PYTHONPATH -u PYTHONHOME PYTHONPATH=. nice -n 19 ionice -c3 taskset -c 8,9 \
    .venv-gpu/bin/python3 -u lens/salience.py --task max2 --steps 5000 --head-steps 400 --n-truth 200 --n-eval 100 \
    --n-pos 8 --d 48 --layers 2 --heads 4 --lr 0.02 --seed "$S" > "$LOG" 2>&1
  RC=$?
  if ! grep -q 'AUROC  salience layer' "$LOG"; then
    echo "  seed $S CRASHED rc=$RC - tail:" | tee -a "$OUT"; tail -6 "$LOG" | tee -a "$OUT"; continue
  fi
  grep -E '^AUROC|^margin|^Spearman|^P1 |^P2 |^P3 |FALSIFIER|^ANSWER ACCURACY|OUTCOME' "$LOG" | tee -a "$OUT"
done
echo "SALIENCE-CERT2 COMPLETE" | tee -a "$OUT"
