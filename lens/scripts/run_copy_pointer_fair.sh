#!/bin/bash
# THE FAIR POINTER TEST. Previous attempt was invalid: a 0.9M-param scratch model against the 15.5M pretrained one.
# Here the SAME checkpoint, the same task, the same 3000 steps, the same lr 0.3, the same batch 256 - only the pointer
# pathway differs. Baseline to beat: 17.5% taught / 0.0% held-out with no pointer.
# PREDICTION: taught above 60% and held-out above 30%, because the operation becomes representable.
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
export OPENBLAS_NUM_THREADS=2
LOG=lens/runs/COPY-POINTER-FAIR.txt
{
echo "=== $(date '+%F %T') FAIR pointer arm on the d512 checkpoint: 3000 steps, lr 0.3, batch 256, GPU ==="
nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/scripts/train_copy_task.py \
  --pointer --steps 3000 --batch 256 --lr 0.3 --eval-every 500 --out copy_ptrfair_s0 --device gpu
echo "=== $(date '+%F %T') FAIR POINTER DONE rc=$? ==="
} >> $LOG 2>&1
