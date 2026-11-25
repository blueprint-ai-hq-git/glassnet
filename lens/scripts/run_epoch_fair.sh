#!/bin/bash
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
nice -n 19 ionice -c3 taskset -c 10,11 \
  .venv-gpu/bin/python3 -u exp_epoch_fair.py 2>&1 | tee lens/runs/EPOCH-FAIR.out
rc=${PIPESTATUS[0]}
echo "EPOCHFAIR EXIT=$rc" | tee -a lens/runs/EPOCH-FAIR.out
[ "$rc" -eq 0 ] && touch lens/runs/EPOCH-FAIR-DONE
exit "$rc"
