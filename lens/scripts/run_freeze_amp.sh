#!/bin/bash
# FREEZE + AMPLIFY: the combination the evidence points at.
#   frozen pointer alone        0.2% held-out  (cannot vote loudly enough)
#   bounded gate                3.8%           (can only attenuate)
#   unbounded gate             14.8-16.5%      (can amplify, but the pointer is trainable and corpus batches erode it)
#   THIS ARM: pointer FROZEN at its 58.0% ability AND an unbounded gate, so nothing can erode it and it can still win.
# PREDICTION: held-out copying at or above 30%, language at or above 25%.
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
export OPENBLAS_NUM_THREADS=2
export CHAT_DATA_DIR="$PWD/data/chat/prepared_mix_ctrl_honest"
LOG=lens/runs/FREEZE-AMP.txt
{
echo "=== $(date '+%F %T') freeze + unbounded gate: 90% corpus, 12000 steps, lr 0.3 ==="
nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/scripts/train_copy_task.py \
  --ckpt-from "$PWD/lens/runs/chat/copy_ponly_s0_final.npz" \
  --pointer --pointer-qk --amp-gate --freeze-pointer --unset-pointer-only --corpus-frac 0.9 \
  --train-items 200000 --steps 12000 --batch 256 --lr 0.3 --eval-every 2000 --out freezeamp_s0 --device gpu
echo "=== $(date '+%F %T') FREEZE+AMP DONE rc=$? ==="
} >> $LOG 2>&1
