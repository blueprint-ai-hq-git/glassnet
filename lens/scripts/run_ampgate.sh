#!/bin/bash
# UNBOUNDED gate: the pointer is multiplied by 1 + K*sigmoid(sharpness) with K learned, so it can be made LOUDER than
# the competing pathway instead of merely less quiet.
# Evidence chain, all measured today:
#   pointer alone                 58.0% held-out copying
#   + competing pathway            0.2%   (drowned at step zero, before any training)
#   + bounded gate                 3.8%   (a factor in [0,1] can only attenuate)
# PREDICTION: held-out copying at or above 30% while language stays at or above 25%.
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
export OPENBLAS_NUM_THREADS=2
export CHAT_DATA_DIR="$PWD/data/chat/prepared_mix_ctrl_honest"
LOG=lens/runs/AMP-GATE.txt
{
echo "=== $(date '+%F %T') UNBOUNDED gate arm: 90% corpus, 12000 steps, lr 0.3 ==="
nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/scripts/train_copy_task.py \
  --ckpt-from "$PWD/lens/runs/chat/copy_ponly_s0_final.npz" \
  --pointer --pointer-qk --amp-gate --unset-pointer-only --corpus-frac 0.9 \
  --train-items 200000 --steps 12000 --batch 256 --lr 0.3 --eval-every 2000 --out ampgate_s0 --device gpu
echo "=== $(date '+%F %T') AMP GATE DONE rc=$? ==="
} >> $LOG 2>&1
