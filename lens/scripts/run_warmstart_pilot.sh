#!/usr/bin/env bash
# Long-form warm-start pilot: enough steps for the loss to actually move, with validation tracked every 20 steps.
# WHY: 9-step pilots moved nothing, and 9 steps is 144 windows against a model that needed ~17k steps to train. This run exists to answer "does it move at all"
# with enough steps that a flat curve means stuck rather than unfinished.
# Protocol pinned by docs/history/EVAL-PROTOCOL-CORRECTION.md: same windows, same positions, baseline re-measured in the same run.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
OUT=lens/runs/WARMSTART-LONG.txt
: > "$OUT"
echo "=== warm-start long pilot start $(date '+%H:%M') | 120 steps, batch 8, lr 1e-4, clip 1.0 ===" | tee -a "$OUT"
taskset -c 4,5,6,7 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/train_warmstart.py \
  --steps 120 --batch 8 --lr 1e-4 --clip 1.0 --eval-every 20 --out lens/runs/WARMSTART-LONG-RAW.txt 2>&1 \
  | grep -E "step|RESULT|loaded|windows" | tee -a "$OUT"
rc=${PIPESTATUS[0]}
if [ "$rc" -ne 0 ]; then echo "PILOT FAILED rc=$rc" | tee -a "$OUT"; echo "WARMSTART-LONG FAILED" | tee -a "$OUT"; exit 1; fi
echo "=== baseline re-measured in the same protocol ===" | tee -a "$OUT"
taskset -c 0,1 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/check_eval_protocol.py 2>&1 | grep -E "SHIPPED|PILOT|difference" | tee -a "$OUT"
echo "WARMSTART-LONG COMPLETE" | tee -a "$OUT"
