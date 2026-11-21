#!/bin/bash
# L3 SALIENCE CERTIFICATE, attempt 3: is the LAYER unreliable or is the HEAD simply under-trained? (2026-11-21 14:02)
#
# WHAT THE COPY1 CERTIFICATE SHOWED (3 arms, lens/runs/SALIENCE-CERT-COPY1-r5.txt):
#   seed 0  AUROC 0.7130  margin +0.0142  Spearman 0.3955  probe accuracy 94.0%  -> FAILED
#   seed 1  AUROC 0.9542  margin +0.3052  Spearman 0.5080  probe accuracy 98.0%  -> WORKS
#   seed 2  AUROC 0.9353  margin +0.3321  Spearman 0.4437  probe accuracy 100.0% -> WORKS
# P1 met 2 of 3, P2 met 2 of 3, P3 met 1 of 3. NOT certifiable.
#
# THE HYPOTHESIS THIS RUN TESTS, and it is visible in the same table: the layer's quality tracks the INSTRUMENT's quality. The seed whose
# probe was worst learned (94.0%) is the same seed where the layer failed, and the two best-learned probes gave 0.9542 and 0.9353. That
# points at the head fit, not the layer: the head was trained for only 400 steps on 200 sequences = 1,600 points, which is a very small
# fit for a 49-parameter probe.
#
# THE ONE CHANGE: head training 400 -> 1500 steps and truth sequences 200 -> 400 (3,200 points). Task, model, steps, seeds, bars and
# falsifier are all unchanged. If the layer is fine, all three seeds clear 0.90. If it is genuinely unreliable, it will not, and that is
# the answer.
#
# PREDICTIONS: P1 AUROC >= 0.90 on ALL THREE seeds (mean >= 0.93). P2 margin >= +0.02 on all three. P3 Spearman >= 0.50 on all three.
#   Validity: an arm below 90% probe accuracy is INVALID and gives no verdict.
# FALSIFIER: any seed still below 0.90 with the better-trained head and a valid instrument -> the layer is NOT reliable, L3 FAILS, and the
#   honest statement is that a linear read of the hidden state cannot be certified as "the network knows what mattered".
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
RUN_TAG=${RUN_TAG:-$(date +%Y%m%d-%H%M)}
OUT=lens/runs/SALIENCE-CERT3-${RUN_TAG}.txt
: >> "$OUT"
echo "=== L3 certificate copy1, head 1500 steps / 400 truth seqs, 3 seeds, $(date '+%F %T') ===" | tee -a "$OUT"
for S in 0 1 2; do
  LOG="lens/runs/chain_salcert3_s${S}_${RUN_TAG}.out"
  echo "--- seed $S ---" | tee -a "$OUT"
  env -u PYTHONPATH -u PYTHONHOME PYTHONPATH=. nice -n 19 ionice -c3 taskset -c 8,9 \
    .venv-gpu/bin/python3 -u lens/salience.py --task copy1 --steps 3000 --head-steps 1500 --n-truth 400 --n-eval 200 \
    --n-pos 8 --d 48 --layers 2 --heads 4 --lr 0.02 --seed "$S" > "$LOG" 2>&1
  RC=$?
  if ! grep -q 'AUROC  salience layer' "$LOG"; then
    echo "  seed $S CRASHED rc=$RC - tail:" | tee -a "$OUT"; tail -6 "$LOG" | tee -a "$OUT"; continue
  fi
  grep -E '^AUROC|^margin|^Spearman|^P1 |^P2 |^P3 |FALSIFIER|^ANSWER ACCURACY|OUTCOME' "$LOG" | tee -a "$OUT"
done
echo "SALIENCE-CERT3 COMPLETE" | tee -a "$OUT"
