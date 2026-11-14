#!/bin/bash
# Force the first benchmark task to a real score: in-window copying.
# Predictions C1/C2/C3 are recorded in the header of lens/scripts/train_copy_task.py BEFORE this ran.
# Learning rate raised from the 0.05 default to 0.3 after a 200-step CPU smoke test moved the loss only 9.3249 -> 9.2049.
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
export OPENBLAS_NUM_THREADS=2
LOG=lens/runs/COPY-TASK.txt
{
echo "=== $(date '+%F %T') copy-task arm: 3000 steps, lr 0.3, batch 256, GPU ==="
nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/scripts/train_copy_task.py \
  --steps 3000 --batch 256 --lr 0.3 --eval-every 500 --out copy_s0 --device gpu
echo "=== $(date '+%F %T') COPY TASK DONE rc=$? ==="
} >> $LOG 2>&1
