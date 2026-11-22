#!/bin/bash
# queue work item: the nonlinearity check on the day's load-bearing negative result
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
OUT=lens/runs/READOUT-NONLINEAR-$(date +%Y%m%d-%H%M).txt
env -u PYTHONPATH -u PYTHONHOME PYTHONPATH=. nice -n 19 ionice -c3 taskset -c 6,7 \
  .venv-gpu/bin/python3 -u tools/concept_readout_nonlinear.py 2>&1 | tee "$OUT"
cp "$OUT" lens/runs/READOUT-NONLINEAR-DONE
