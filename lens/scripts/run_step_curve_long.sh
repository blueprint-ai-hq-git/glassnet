#!/bin/bash
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
nice -n 19 ionice -c3 taskset -c 10,11 \
  .venv-gpu/bin/python3 -u exp_step_curve_long.py 2>&1 | tee lens/runs/STEP-CURVE-LONG.out
rc=${PIPESTATUS[0]}
echo "LONG EXIT=$rc" | tee -a lens/runs/STEP-CURVE-LONG.out
[ "$rc" -eq 0 ] && touch lens/runs/STEP-CURVE-LONG-DONE
exit "$rc"
