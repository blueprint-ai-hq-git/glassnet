#!/bin/bash
# PATH DROPOUT arm: on half the batches the dmix competitor is switched off, so the pointer must answer alone.
# Evidence: pointer alone copies 58.0% of held-out words; with dmix present, 0.5%. The taught-word loss is already
# satisfied by dmix, so the pointer never gets the pressure to win (docs/history/POINTER-GENERALISES.md).
# Evaluation is always on the ASSEMBLED model, i.e. the one we would actually ship.
# PREDICTION: held-out copying above 50% while taught-word copying stays above 90%.
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
export OPENBLAS_NUM_THREADS=2
LOG=lens/runs/COPY-DROPOUT.txt
{
echo "=== $(date '+%F %T') path-dropout 0.5 arm: 200k windows, 6000 steps, lr 0.3, GPU ==="
nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/scripts/train_copy_task.py \
  --pointer --pointer-qk --path-dropout 0.5 --train-items 200000 --steps 6000 --batch 256 --lr 0.3 \
  --eval-every 1000 --out copy_drop_s0 --device gpu
echo "=== $(date '+%F %T') DROPOUT DONE rc=$? ==="
} >> $LOG 2>&1
