#!/bin/bash
# Same mixture, half the batches from the copy task instead of a tenth.
# Why: the 90/10 arm reached LANGUAGE 29.43% (against 24.27% before it, same ruler) but only TAUGHT copy 7.3% and
# HELD-OUT 0.2%, because 10% of 8,000 steps is 800 copy batches - not enough for the pointer to learn a new operation.
# PREDICTION: held-out copy at or above 30% while language stays at or above 25%.
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
export OPENBLAS_NUM_THREADS=2
export CHAT_DATA_DIR="$PWD/data/chat/prepared_mix_ctrl_honest"
LOG=lens/runs/MIXED-50.txt
{
echo "=== $(date '+%F %T') MIXED 50/50 arm: 8000 steps, lr 0.3, GPU ==="
nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/scripts/train_copy_task.py \
  --pointer --pointer-qk --corpus-frac 0.5 --train-items 200000 --steps 8000 --batch 256 --lr 0.3 \
  --eval-every 1000 --out mixed50_s0 --device gpu
echo "=== $(date '+%F %T') MIXED50 DONE rc=$? ==="
} >> $LOG 2>&1
