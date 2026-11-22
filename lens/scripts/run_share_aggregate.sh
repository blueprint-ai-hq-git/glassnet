#!/bin/bash
# THE AGGREGATE STATISTIC ON ALL THREE CHECKPOINTS, AT 200 WINDOWS (2026-11-22 15:28)
#
# The previous three-checkpoint comparison used the invalid mean-of-ratios at 60 windows. Redone properly: the AGGREGATE share
# (total concept contribution / total margin) and the 22-23-of-36 split, at 200 windows.
#
# PREDICTIONS, WRITTEN BEFORE THE RUN:
#   P1 the aggregate concept share is below 35% on ALL THREE checkpoints - i.e. the readable layer is a minority of the decision
#      everywhere, not just on one model.
#   P2 the positive-supply count stays in 21..25 of 36 on all three.
# FALSIFIER: any checkpoint with an aggregate concept share above 50% -> the readable layer is a majority of the decision on at least
#   one model, and the repair target is checkpoint-specific rather than universal.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
RUN_TAG=${RUN_TAG:-$(date +%Y%m%d-%H%M)}
OUT=lens/runs/SHARE-AGG-${RUN_TAG}.txt
: >> "$OUT"
echo "=== aggregate concept share on 3 checkpoints, 200 windows, $(date '+%F %T') ===" | tee -a "$OUT"
for CK in lens/runs/chat/d1024_s1_best.npz lens/runs/chat/d1024_e9_s1_best.npz lens/runs/chat/direct1024_d512_s0_best.npz; do
  LOG="lens/runs/chain_agg_$(basename "$CK" .npz)_${RUN_TAG}.out"
  echo "--- $(basename "$CK") ---" | tee -a "$OUT"
  env -u PYTHONPATH -u PYTHONHOME PYTHONPATH=. nice -n 19 ionice -c3 taskset -c 6,7 \
    .venv-gpu/bin/python3 -u tools/concept_rank.py --ckpt "$CK" --windows 200 --top 8 --fixed-runner > "$LOG" 2>&1
  RC=$?
  if ! grep -q 'AGGREGATE' "$LOG"; then echo "  CRASHED rc=$RC" | tee -a "$OUT"; tail -3 "$LOG" | tee -a "$OUT"; continue; fi
  grep -E 'windows:.*max|POSITIVE|MEDIAN per|AGGREGATE|bias plus|top-8 concepts among' "$LOG" | tee -a "$OUT"
done
echo "SHARE-AGG COMPLETE" | tee -a "$OUT"
