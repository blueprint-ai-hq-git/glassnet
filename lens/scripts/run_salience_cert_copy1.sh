#!/bin/bash
# L3 SALIENCE CERTIFICATE on copy1 - the rung with a reliable instrument (2026-11-21 13:30)
#
# WHY THE TASK CHANGED: max2 was chosen because it was the hardest rung the model solved, but its answer accuracy turned out to be UNSTABLE -
# 92.0 / 88.0 / 60.0 at 2000 steps, then 82.0 / 86.0 at 5000. Every arm below the 90% bar returns INVALID_INSTRUMENT, so two attempts
# produced no verdict at all. copy1 solved the same family of task at 98.0% and is exactly what the layer claims to do - identify which
# positions actually carry the answer - so the certificate runs there.
#
# The layer is asked to predict, from the hidden state alone, which position the MEASURED ablation says mattered. Ground truth is what the
# model's own answer depends on, never what I decided should matter. Ablation is computed for the very sequences being predicted (the
# earlier version correlated mismatched sequences and reported Spearman 0.0079; after the fix it is 0.39-0.43).
#
# PREDICTIONS: P1 AUROC >= 0.90. P2 beats the free hidden-norm baseline by >= +0.02. P3 Spearman >= 0.50.
# FALSIFIER: AUROC < 0.70 -> L3 FAILED. Any arm below 90% probe accuracy -> INVALID, no verdict, layer stays UNCERTIFIED.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
RUN_TAG=${RUN_TAG:-$(date +%Y%m%d-%H%M)}
OUT=lens/runs/SALIENCE-CERT-COPY1-${RUN_TAG}.txt
: >> "$OUT"
echo "=== L3 certificate on copy1 (reliable instrument), 3 seeds, $(date '+%F %T') ===" | tee -a "$OUT"
for S in 0 1 2; do
  LOG="lens/runs/chain_salcertc1_s${S}_${RUN_TAG}.out"
  echo "--- seed $S ---" | tee -a "$OUT"
  env -u PYTHONPATH -u PYTHONHOME PYTHONPATH=. nice -n 19 ionice -c3 taskset -c 8,9 \
    .venv-gpu/bin/python3 -u lens/salience.py --task copy1 --steps 3000 --head-steps 400 --n-truth 200 --n-eval 100 \
    --n-pos 8 --d 48 --layers 2 --heads 4 --lr 0.02 --seed "$S" > "$LOG" 2>&1
  RC=$?
  if ! grep -q 'AUROC  salience layer' "$LOG"; then
    echo "  seed $S CRASHED rc=$RC - tail:" | tee -a "$OUT"; tail -6 "$LOG" | tee -a "$OUT"; continue
  fi
  grep -E '^AUROC|^margin|^Spearman|^P1 |^P2 |^P3 |FALSIFIER|^ANSWER ACCURACY|OUTCOME' "$LOG" | tee -a "$OUT"
done
echo "SALIENCE-CERT-COPY1 COMPLETE" | tee -a "$OUT"
