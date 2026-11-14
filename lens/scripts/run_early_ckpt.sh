#!/bin/bash
# RE-MEASURE THE STEP-2,000 RESULT AND KEEP THE CHECKPOINT.
# Two defects this fixes at once:
#   1. the best held-out copying of the whole day happens at step 2,000 (63.7% mean over 3 seeds) and NO checkpoint from
#      that point survived, because only _final was ever written - the result could not be reloaded or reused;
#   2. that number rested on 600 evaluation items.
# This run keeps a checkpoint at every evaluation, tracks the best by held-out copying, and evaluates on 1,500 items per
# side (3,000 total).
# PREDICTION, before it runs: held-out copying at step 2,000 of 50% or better on both seeds.
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
export OPENBLAS_NUM_THREADS=2
export CHAT_DATA_DIR="$PWD/data/chat/prepared_mix_ctrl_honest"
LOG=lens/runs/EARLY-CKPT.txt
{
echo "=== $(date '+%F %T') waiting for the GPU to be free ==="
for i in $(seq 1 120); do
  if ! systemctl --user is-active --quiet glassnet-lfffrozen; then break; fi
  sleep 30
done
if systemctl --user is-active --quiet glassnet-lfffrozen; then
  echo "gave up waiting for the GPU after 60 minutes - aborting rc 3"
  exit 3
fi
echo "=== $(date '+%F %T') GPU free, starting ==="
for SEED in 0 2; do
  echo "=== $(date '+%F %T') EARLY seed $SEED: 4000 steps, eval every 1000, 1500 items per side ==="
  nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/scripts/train_copy_task.py \
    --ckpt-from "$PWD/lens/runs/chat/copy_ponly_s0_final.npz" --seed $SEED --items-eval 1500 \
    --pointer --pointer-qk --route-gate --unset-pointer-only --corpus-frac 0.9 \
    --train-items 200000 --steps 4000 --batch 256 --lr 0.3 --eval-every 1000 --out early_s$SEED --device gpu
  echo "=== $(date '+%F %T') seed $SEED done rc=$? ==="
done
echo "=== $(date '+%F %T') EARLY-CKPT DONE rc=$? ==="
} >> $LOG 2>&1
