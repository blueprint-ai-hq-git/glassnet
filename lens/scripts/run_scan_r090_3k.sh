#!/bin/bash
# The matched control for run_scan_r100_3k.sh: identical in every way except TARGET_RADIUS=0.9. See that script's header for the measured basis and the pre-registered
# predictions P1-P3 and the falsifier.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
env -u PYTHONPATH -u PYTHONHOME CK_PREFIX=scan11_r090 BATCH=32 STEPS=3000 TARGET_RADIUS=0.9 DEC_LAMBDA=0.5 \
  READOUT_NORM=1 LOG=lens/runs/SCAN11-R090-3K.txt taskset -c 4,5,6,7 nice -n 19 ionice -c3 \
  .venv-gpu/bin/python3 -u lens/scripts/train_scan9.py 2>&1 | tee -a /dev/null
