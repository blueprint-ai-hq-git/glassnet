#!/bin/bash
# L3 SALIENCE CERTIFICATE, on the rung the model can actually solve (2026-11-21 12:22)
#
# THE LADDER DECIDED THIS: copy1 98.0%, max2 92.0%, but sum2fixed 2.0% and sum2 at chance. A layer cannot be certified on a task the
# model cannot learn - the ablation ground truth would be noise. So the certificate runs on max2, the hardest rung the model solves.
#
# The layer must predict, from the hidden state alone, which positions the MEASURED ablation says mattered. Ground truth is what the
# model's own answer actually depends on, not what I decided should matter.
#
# PREDICTIONS: P1 AUROC >= 0.90 against the ablation-derived top-2 positions. P2 beats the free hidden-norm baseline by >= +0.02.
#   P3 Spearman >= 0.50 between predicted importance and measured ablation effect (rank is not enough; the slope must track).
# FALSIFIER: AUROC < 0.70 -> L3 FAILED. And any run where the model cannot answer the probe is INVALID and gives no verdict.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
RUN_TAG=${RUN_TAG:-$(date +%Y%m%d-%H%M)}
OUT=lens/runs/SALIENCE-CERT-${RUN_TAG}.txt
: >> "$OUT"
echo "=== L3 salience certificate on max2, 3 seeds, $(date '+%F %T') ===" | tee -a "$OUT"
for S in 0 1 2; do
  LOG="lens/runs/chain_salcert_s${S}_${RUN_TAG}.out"
  echo "--- seed $S ---" | tee -a "$OUT"
  env -u PYTHONPATH -u PYTHONHOME PYTHONPATH=. nice -n 19 ionice -c3 taskset -c 4,5 \
    .venv-gpu/bin/python3 -u lens/salience.py --task max2 --steps 2000 --head-steps 400 --n-truth 200 --n-eval 100 \
    --n-pos 8 --d 48 --layers 2 --heads 4 --lr 0.02 --seed "$S" > "$LOG" 2>&1
  RC=$?
  if ! grep -q 'AUROC  salience layer' "$LOG"; then
    echo "  seed $S CRASHED or INVALID rc=$RC - tail:" | tee -a "$OUT"; tail -6 "$LOG" | tee -a "$OUT"; continue
  fi
  grep -E '^AUROC|^margin|^Spearman|^P1 |^P2 |^P3 |FALSIFIER|^ANSWER ACCURACY|OUTCOME' "$LOG" | tee -a "$OUT"
done
echo "SALIENCE-CERT COMPLETE" | tee -a "$OUT"
