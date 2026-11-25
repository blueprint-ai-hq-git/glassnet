#!/bin/bash
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
nice -n 19 ionice -c3 taskset -c 10,11 \
  .venv-gpu/bin/python3 -u exp_coverage_boundary.py 2>&1 | tee lens/runs/COVERAGE-BOUNDARY.out
rc=${PIPESTATUS[0]}
echo "COVBOUND EXIT=$rc" | tee -a lens/runs/COVERAGE-BOUNDARY.out
[ "$rc" -eq 0 ] && touch lens/runs/COVERAGE-BOUNDARY-DONE
exit "$rc"
