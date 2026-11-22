#!/bin/bash
# IS THE 993% / -893% NEAR-CANCELLATION A PROPERTY OF THE ARCHITECTURE, OR OF ONE CHECKPOINT? (2026-11-22 15:16)
#
# MEASURED on lens/runs/chat/d1024_s1_best.npz with the now-valid instrument (accounting closes at 1.776e-15):
#     the concept layer supplies 993.4% of the margin, and the bias+direct path removes 893.4% of it.
# So the readable middle layer is ten times larger than the answer it produces, and the answer is a ~1% residue. If that holds on
# every checkpoint, it is a property of how the answer head reads the concepts and the repair is structural. If it varies, it is a
# training accident on one model and the repair is different.
#
# PREDICTIONS, WRITTEN BEFORE THE RUN:
#   P1 the concept layer supplies more than 300% of the margin on ALL THREE checkpoints -> structural, not one model's accident.
#   P2 the accounting closes at or below 1e-9 on all three (the instrument is valid on each).
# FALSIFIER: any checkpoint where the concept share is <= 150% -> the cancellation is not universal, and the repair must be
#   conditioned on what differs between the checkpoints.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
RUN_TAG=${RUN_TAG:-$(date +%Y%m%d-%H%M)}
OUT=lens/runs/CONCEPT-SHARE-${RUN_TAG}.txt
: >> "$OUT"
echo "=== is the concept-layer near-cancellation universal? $(date '+%F %T') ===" | tee -a "$OUT"
for CK in lens/runs/chat/d1024_s1_best.npz lens/runs/chat/d1024_e9_s1_best.npz lens/runs/chat/direct1024_d512_s0_best.npz; do
  [ -f "$CK" ] || { echo "--- $CK : MISSING, skipped" | tee -a "$OUT"; continue; }
  LOG="lens/runs/chain_share_$(basename "$CK" .npz)_${RUN_TAG}.out"
  echo "--- $(basename "$CK") ---" | tee -a "$OUT"
  env -u PYTHONPATH -u PYTHONHOME PYTHONPATH=. nice -n 19 ionice -c3 taskset -c 6,7 \
    .venv-gpu/bin/python3 -u tools/concept_rank.py --ckpt "$CK" --windows 60 --top 8 --fixed-runner > "$LOG" 2>&1
  RC=$?
  if ! grep -q 'accounts for' "$LOG"; then echo "  CRASHED rc=$RC" | tee -a "$OUT"; tail -3 "$LOG" | tee -a "$OUT"; continue; fi
  grep -E 'windows:.*max \|sum|POSITIVE|accounts for|top-8 concepts among' "$LOG" | tee -a "$OUT"
done
echo "CONCEPT-SHARE COMPLETE" | tee -a "$OUT"
