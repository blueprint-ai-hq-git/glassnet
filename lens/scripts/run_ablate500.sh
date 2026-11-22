#!/bin/bash
# queue item: the readable-route ablation at 500 windows instead of 200 (stability of the 5.5-18.0% finding)
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
OUT=lens/runs/ABLATE500-$(date +%Y%m%d-%H%M).txt
env -u PYTHONPATH -u PYTHONHOME PYTHONPATH=. nice -n 19 ionice -c3 taskset -c 6,7 \
  .venv-gpu/bin/python3 -u tools/direct_ablation.py --windows 500 2>&1 | tee "$OUT"
cp "$OUT" lens/runs/ABLATE500-DONE
