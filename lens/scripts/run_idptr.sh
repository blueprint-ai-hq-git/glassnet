#!/bin/bash
# IDENTITY POINTER: the copy route has no learned readout matrix at all.
# Evidence: on early_s0_best (the 70.2% checkpoint) the identity readout scored 85.3% held-out copying against 71.5% for
# the learned ptrW on identical items (tools/identity_pointer_eval.py). It also cannot be overwritten, because there is
# nothing there to train.
# PREDICTION: held-out copying at or above 75% at the best checkpoint, with language at or above 16%.
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
export OPENBLAS_NUM_THREADS=2
export CHAT_DATA_DIR="$PWD/data/chat/prepared_mix_ctrl_honest"
LOG=lens/runs/IDPTR.txt
{
echo "=== $(date '+%F %T') IDENTITY POINTER: 5000 steps, mixture 0.9, eval every 1000, 1500 items/side ==="
nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/scripts/train_copy_task.py \
  --ckpt-from "$PWD/lens/runs/chat/copy_ponly_s0_final.npz" --items-eval 1500 \
  --pointer --pointer-qk --route-gate --identity-pointer --unset-pointer-only --corpus-frac 0.9 \
  --train-items 200000 --steps 5000 --batch 256 --lr 0.3 --eval-every 1000 --out idptr_s0 --device gpu
echo "=== $(date '+%F %T') IDPTR DONE rc=$? ==="
} >> $LOG 2>&1
