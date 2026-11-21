#!/bin/bash
# L3 CERTIFICATE ON THE FIXED INSTRUMENT (2026-11-21 14:15)
#
# Every L3 number so far was measured on glass_lm BEFORE the batch-leak fix, so none of them is final. This re-runs the certificate on
# the corrected model.
#
# WHAT THE LEAKY RUNS SAID, for comparison only (they are provisional):
#   head 400 steps : AUROC 0.7130 / 0.9542 / 0.9353 ; margin +0.0142 / +0.3052 / +0.3321 ; Spearman 0.3955 / 0.5080 / 0.4437
#   head 1500 steps: margin got BIGGER and consistent (+0.1707, +0.1693) but absolute AUROC FELL (0.8058, 0.7755) and the free-baseline
#                    AUROC fell too (0.6062, 0.6490) - so a bigger margin was partly a weaker baseline, not a better layer.
#   Both attempts miss P1 (AUROC >= 0.90) on most seeds. L3 is not certifiable as described.
#
# PREDICTIONS: unchanged - P1 AUROC >= 0.90, P2 margin >= +0.02, P3 Spearman >= 0.50, on ALL THREE seeds.
# FALSIFIER: if P1 is still not met on all three seeds with a valid instrument, L3 is reported FAILED as specified and the layer is
#   redesigned rather than re-tuned - which means being honest that a linear read of the hidden state is not a reliable importance
#   signal at this size.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
RUN_TAG=${RUN_TAG:-$(date +%Y%m%d-%H%M)}
OUT=lens/runs/CERT-FIXED-${RUN_TAG}.txt
: >> "$OUT"
echo "=== L3 certificate on the FIXED instrument, copy1, 3 seeds, $(date '+%F %T') ===" | tee -a "$OUT"
for S in 0 1 2; do
  LOG="lens/runs/chain_certfix_s${S}_${RUN_TAG}.out"
  echo "--- seed $S ---" | tee -a "$OUT"
  env -u PYTHONPATH -u PYTHONHOME PYTHONPATH=. nice -n 19 ionice -c3 taskset -c 8,9 \
    .venv-gpu/bin/python3 -u lens/salience.py --task copy1 --steps 3000 --head-steps 800 --n-truth 400 --n-eval 200 \
    --n-pos 8 --d 48 --layers 2 --heads 4 --lr 0.02 --seed "$S" > "$LOG" 2>&1
  RC=$?
  if ! grep -q 'AUROC  salience layer' "$LOG"; then
    echo "  seed $S CRASHED rc=$RC" | tee -a "$OUT"; tail -5 "$LOG" | tee -a "$OUT"; continue
  fi
  grep -E '^AUROC|^margin|^Spearman|^P1 |^P2 |^P3 |FALSIFIER|^ANSWER ACCURACY|OUTCOME' "$LOG" | tee -a "$OUT"
done
echo "CERT-FIXED COMPLETE" | tee -a "$OUT"
