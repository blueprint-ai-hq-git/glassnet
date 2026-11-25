#!/bin/bash
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
for lr in 0.05 0.02 0.01; do
  echo "===== LR $lr ====="
  LR=$lr nice -n 19 ionice -c3 taskset -c 10,11 \
    .venv-gpu/bin/python3 -u exp_lr_stability.py 2>&1 | grep -E "steps |OUTCOME|P1|P2|P3"
done | tee lens/runs/LR-STAB.out
echo "LRSTAB DONE" | tee -a lens/runs/LR-STAB.out
