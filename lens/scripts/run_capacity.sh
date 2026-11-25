#!/bin/bash
# capacity test: same pool, same steps, two widths. Prediction written in exp_capacity.py before running.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
{
  nice -n 19 ionice -c3 taskset -c 10,11 .venv-gpu/bin/python3 -u exp_capacity.py --d 128 --hidden 512
  echo "---"
  nice -n 19 ionice -c3 taskset -c 10,11 .venv-gpu/bin/python3 -u exp_capacity.py --d 256 --hidden 1024
} 2>&1 | tee lens/runs/CAPACITY.out
rc=${PIPESTATUS[0]}
echo "CAPACITY EXIT=$rc" | tee -a lens/runs/CAPACITY.out
[ "$rc" -eq 0 ] && touch lens/runs/CAPACITY-DONE
exit "$rc"
