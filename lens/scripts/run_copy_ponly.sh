#!/bin/bash
# POINTER-ONLY arm: remove the competing pathways entirely.
# Evidence: isolated, the pointer copies 66.3% of held-out words and lands on the answer position 85.7% of the time,
# but the assembled model scores 0.5%, and a learned gate did not help (93.2% / 0.5%) because a shared gate is driven by
# a loss computed on taught words only, where the other pathways already win.
# PREDICTION, before the run: held-out copying at 50% or better, tracking the isolated 66.3%.
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
export OPENBLAS_NUM_THREADS=2
LOG=lens/runs/COPY-PONLY.txt
{
echo "=== $(date '+%F %T') POINTER-ONLY arm: 200k windows, 6000 steps, lr 0.3, GPU ==="
nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/scripts/train_copy_task.py \
  --pointer --pointer-qk --pointer-only --train-items 200000 --steps 6000 --batch 256 --lr 0.3 \
  --eval-every 1000 --out copy_ponly_s0 --device gpu
echo "=== $(date '+%F %T') POINTER ONLY DONE rc=$? ==="
} >> $LOG 2>&1
