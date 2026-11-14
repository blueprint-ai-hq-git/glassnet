#!/bin/bash
# LANGUAGE FIRST WITH THE POINTER FROZEN. The previous two-stage arm failed (held-out copy 6.8% against a 50% prediction)
# and the reason is visible in its own numbers: stage 1 was language-only, and language-only training still pushed
# gradients through the pointer pathway even though no copy items were in the batch, so the pointer was damaged while it
# was not being used. Stage 2 then had to rebuild it in 2,500 steps and managed 84.5% taught / 6.8% held-out.
# THIS ARM: freeze the pointer during stage 1 so language cannot touch it, then unfreeze for the short stage 2.
# PREDICTION: held-out copying at or above 40% with language at or above 24%.
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
export OPENBLAS_NUM_THREADS=2
export CHAT_DATA_DIR="$PWD/data/chat/prepared_mix_ctrl_honest"
LOG=lens/runs/LANG-FIRST-FROZEN.txt
{
echo "=== $(date '+%F %T') STAGE 1: language only, pointer FROZEN, 10000 steps ==="
nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/scripts/train_copy_task.py \
  --ckpt-from "$PWD/lens/runs/chat/copy_ponly_s0_final.npz" \
  --pointer --pointer-qk --route-gate --freeze-pointer --unset-pointer-only --corpus-frac 1.0 \
  --train-items 200000 --steps 10000 --batch 256 --lr 0.3 --eval-every 2500 --out lff_stage1 --device gpu
echo "=== $(date '+%F %T') STAGE 2: mixture, pointer unfrozen, 2000 steps at lr 0.05 ==="
nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/scripts/train_copy_task.py \
  --ckpt-from "$PWD/lens/runs/chat/lff_stage1_final.npz" \
  --pointer --pointer-qk --route-gate --unset-pointer-only --corpus-frac 0.5 \
  --train-items 200000 --steps 2000 --batch 256 --lr 0.05 --eval-every 500 --out lff_stage2 --device gpu
echo "=== $(date '+%F %T') LANG-FIRST-FROZEN DONE rc=$? ==="
} >> $LOG 2>&1
