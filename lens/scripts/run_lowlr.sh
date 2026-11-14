#!/bin/bash
# ORDER-OF-LEARNING arm: the last untried lever. Copying is already converged (copy_ponly_s0_final = 58.0% held-out),
# so now introduce language at a LOW learning rate (0.02 instead of 0.3) so the copy operation is BENT rather than
# overwritten. Nothing is frozen, no gate tricks: the low rate is the protection.
# PREDICTION: held-out copying at or above 30% with language at or above 25%, averaged over the last three checkpoints
# (the rule adopted after the single-checkpoint mistake).
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
export OPENBLAS_NUM_THREADS=2
export CHAT_DATA_DIR="$PWD/data/chat/prepared_mix_ctrl_honest"
LOG=lens/runs/LOW-LR.txt
{
echo "=== $(date '+%F %T') order-of-learning: copy first, language at lr 0.02, 18000 steps ==="
nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/scripts/train_copy_task.py \
  --ckpt-from "$PWD/lens/runs/chat/copy_ponly_s0_final.npz" \
  --pointer --pointer-qk --amp-gate --unset-pointer-only --corpus-frac 0.9 \
  --train-items 200000 --steps 18000 --batch 256 --lr 0.02 --eval-every 2000 --out lowlr_s0 --device gpu
echo "=== $(date '+%F %T') LOWLR DONE rc=$? ==="
} >> $LOG 2>&1
