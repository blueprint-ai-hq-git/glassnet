#!/bin/bash
# Same fair pointer arm, 5x the steps. The 3000-step run reached 18.3% taught / 0.0% held-out but the last 1000 steps
# gained 3.3 pp (15.0 -> 18.3) after gaining 11 pp in the 500 before, so it was still climbing and the budget - not the
# architecture - was the binding constraint at that point. Verdict requires seeing the curve flatten.
# PREDICTION, recorded before this run: taught words above 60% and held-out above 30% within 15,000 steps. If held-out
# is still 0.0% at 15,000 steps while taught words keep rising, the pointer is memorising the answer set and the next
# change must be LEARNED query/key projections rather than more steps.
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
export OPENBLAS_NUM_THREADS=2
LOG=lens/runs/COPY-POINTER-LONG.txt
{
echo "=== $(date '+%F %T') pointer arm, 15,000 steps, lr 0.3, batch 256, GPU ==="
nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/scripts/train_copy_task.py \
  --pointer --steps 15000 --batch 256 --lr 0.3 --eval-every 1500 --out copy_ptrlong_s0 --device gpu
echo "=== $(date '+%F %T') POINTER LONG DONE rc=$? ==="
} >> $LOG 2>&1
