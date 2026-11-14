#!/bin/bash
# PROTECTED POINTER: separate embedding table, and BOTH the pointer matrices and that table frozen during the language
# stage. This is the only combination not yet tried, and it is the one the evidence points at:
#   frozen matrices + shared embedding   -> 0.2% held-out (the shared table moved underneath the pointer)
#   separate embedding, nothing frozen    -> learned back to 15.7% by luck, not protected
#   frozen matrices, language stage        -> language 17.0% (worse than 26.8% unfrozen) and copy 3.2%
# PREDICTION: language at or above 24% in stage 1 (the pointer cannot steal capacity), and held-out copying at or above
# 40% after the short stage 2.
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
export OPENBLAS_NUM_THREADS=2
export CHAT_DATA_DIR="$PWD/data/chat/prepared_mix_ctrl_honest"
LOG=lens/runs/PROTECTED-POINTER.txt
{
echo "=== $(date '+%F %T') STAGE 1: language only, pointer + own embedding FROZEN, 10000 steps ==="
nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/scripts/train_copy_task.py \
  --ckpt-from "$PWD/lens/runs/chat/copy_ponly_s0_final.npz" \
  --pointer --pointer-qk --route-gate --sep-emb --freeze-pointer --unset-pointer-only --corpus-frac 1.0 \
  --train-items 200000 --steps 10000 --batch 256 --lr 0.3 --eval-every 2500 --out prot_stage1 --device gpu
echo "=== $(date '+%F %T') STAGE 2: mixture, everything trainable, 2000 steps at lr 0.05 ==="
nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/scripts/train_copy_task.py \
  --ckpt-from "$PWD/lens/runs/chat/prot_stage1_final.npz" \
  --pointer --pointer-qk --route-gate --sep-emb --unset-pointer-only --corpus-frac 0.5 \
  --train-items 200000 --steps 2000 --batch 256 --lr 0.05 --eval-every 500 --out prot_stage2 --device gpu
echo "=== $(date '+%F %T') PROTECTED DONE rc=$? ==="
} >> $LOG 2>&1
