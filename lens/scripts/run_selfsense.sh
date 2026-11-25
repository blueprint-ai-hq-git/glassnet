#!/bin/bash
# Run the self-sense experiment: three arms, matched steps. One core, low priority so the desktop stays usable.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
nice -n 19 ionice -c3 taskset -c 10,11 \
  .venv-gpu/bin/python3 -u exp_selfsense.py > lens/runs/SELF-SENSE.out 2>&1
echo "SELFSENSE EXIT=$?" >> lens/runs/SELF-SENSE.out
