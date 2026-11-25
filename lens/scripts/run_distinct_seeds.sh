#!/bin/bash
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
nice -n 19 ionice -c3 taskset -c 10,11 \
  .venv-gpu/bin/python3 -u exp_distinct_seeds.py > lens/runs/DISTINCT-SEEDS.out 2>&1
echo "SEEDS EXIT=$?" >> lens/runs/DISTINCT-SEEDS.out
