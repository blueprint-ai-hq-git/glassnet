#!/usr/bin/env bash
# Exposure-bias arm, pre-registered in lens/runs/ROLLOUT-TRAINING-PREDICTIONS.md.
# Gate: free-running accuracy >10% on the 40-step probe, teacher-forced >=16%, repetition <0.5.
# Falsifier: free-running stays <6% => exposure bias was not the binding constraint.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
OUT=lens/runs/ROLLOUT1.txt
: > "$OUT"
echo "=== rollout arm start $(date '+%H:%M') | 300 steps, batch 8, lr 3e-4, frac 0.5, from scan9_ep1500 ===" | tee -a "$OUT"
taskset -c 4,5,6,7 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/train_rollout.py \
  --steps 300 --batch 8 --lr 3e-4 --frac 0.5 --tag rollout1 2>&1 | tee -a "$OUT"
rc=${PIPESTATUS[0]}
if [ "$rc" -ne 0 ]; then echo "ROLLOUT ARM FAILED rc=$rc (rc=2 means the fake-fix detector fired: VOID)" | tee -a "$OUT"; exit 1; fi
echo "=== scoring on the pre-registered probe (same instrument as the baseline) ===" | tee -a "$OUT"
taskset -c 0,1 nice -n 19 .venv-gpu/bin/python3 -u tools/decode_path.py lens/runs/chat/rollout1_final.npz 2>&1 | grep -E "teacher|free-running|VERDICT|scoring" | tee -a "$OUT"
echo "ROLLOUT1 COMPLETE $(date '+%H:%M')" | tee -a "$OUT"
