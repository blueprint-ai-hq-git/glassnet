#!/bin/bash
# Same 50/50 mixture, three times the steps. The 8,000-step run ended with held-out copying still rising at every
# checkpoint (2.7 -> 3.7 -> 4.2%) and language flat at 29.2-29.8%, so the curve had not flattened.
# PREDICTION: held-out copying reaches 20% or better, language stays at or above 25%.
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
export OPENBLAS_NUM_THREADS=2
export CHAT_DATA_DIR="$PWD/data/chat/prepared_mix_ctrl_honest"
LOG=lens/runs/MIXED-50-LONG.txt
{
echo "=== $(date '+%F %T') MIXED 50/50 LONG: 24000 steps, lr 0.3, GPU ==="
nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/scripts/train_copy_task.py \
  --pointer --pointer-qk --corpus-frac 0.5 --train-items 200000 --steps 24000 --batch 256 --lr 0.3 \
  --eval-every 2000 --out mixed50long_s0 --device gpu
echo "=== $(date '+%F %T') MIXED50 LONG DONE rc=$? ==="
} >> $LOG 2>&1
