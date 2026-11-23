#!/bin/bash
# ANSWER THE MYSTERY: HOW DID IT LEARN THE PATTERN? (2026-11-23 07:30)
# Records WHEN each behaviour appears during one training run, on a benchmark fixed before training starts.
# Order of acquisition = the answer to "how did it learn it". Predictions and the falsifier are written inside the script.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
OUT=lens/runs/LEARNING-TRACE-$(date +%Y%m%d-%H%M).txt
env -u PYTHONPATH -u PYTHONHOME PYTHONPATH=. nice -n 19 ionice -c3 taskset -c 6,7 \
  .venv-gpu/bin/python3 -u lens/learning_trace.py --steps 4000 --every 200 --batch 32 --d 64 --layers 2 --heads 4 \
  --lr 0.02 --seed 0 --n-eval 100 2>&1 | tee "$OUT"
cp "$OUT" lens/runs/LEARNING-TRACE-DONE
