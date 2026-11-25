#!/bin/bash
# does the verified 3.9x port buy learning? equal wall-clock, more steps.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
nice -n 19 ionice -c3 taskset -c 10,11 \
  .venv-gpu/bin/python3 -u exp_gpu_steps.py > lens/runs/GPU-STEPS.out 2>&1
rc=$?
echo "GPUSTEPS EXIT=$rc" >> lens/runs/GPU-STEPS.out
[ $rc -eq 0 ] && touch lens/runs/GPU-STEPS-DONE
