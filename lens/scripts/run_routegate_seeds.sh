#!/bin/bash
# THREE-SEED CHECK on the routing recipe. The single run gave 39.5 / 3.2 / 56.2% held-out copying across its last three
# checkpoints (mean 33.0) with language 25.8, and that spread is too wide to call a result from one seed.
# PREDICTION, before the run: mean of last three held-out copying above 20% on both seeds, and language above 22%. If
# either seed collapses to single digits, the 33.0% was noise and the routing change is not yet a finding.
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
export OPENBLAS_NUM_THREADS=2
export CHAT_DATA_DIR="$PWD/data/chat/prepared_mix_ctrl_honest"
LOG=lens/runs/ROUTE-GATE-SEEDS.txt
{
for SEED in 2 3; do
  echo "=== $(date '+%F %T') ROUTE-GATE seed $SEED ==="
  nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/scripts/train_copy_task.py \
    --ckpt-from "$PWD/lens/runs/chat/copy_ponly_s0_final.npz" --seed $SEED \
    --pointer --pointer-qk --route-gate --unset-pointer-only --corpus-frac 0.9 \
    --train-items 200000 --steps 12000 --batch 256 --lr 0.3 --eval-every 2000 --out routegate_s$SEED --device gpu
  echo "=== $(date '+%F %T') seed $SEED done rc=$? ==="
done
} >> $LOG 2>&1
