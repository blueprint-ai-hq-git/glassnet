#!/bin/bash
# The pointer arm, matched to the no-pointer copy run so the comparison is one change: same task generator, same
# 3000 steps, same lr 0.3, same batch 256, same d=64. Predictions C1/C2/C3 in the script header, written first.
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
export OPENBLAS_NUM_THREADS=2
LOG=lens/runs/COPY-POINTER.txt
{
echo "=== $(date '+%F %T') pointer copy arm: 3000 steps, lr 0.3, batch 256, d 64, GPU ==="
nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/scripts/train_copy_pointer.py \
  --steps 3000 --batch 256 --lr 0.3 --d 64 --out copy_ptr_s0
echo "=== $(date '+%F %T') POINTER DONE rc=$? ==="
} >> $LOG 2>&1
