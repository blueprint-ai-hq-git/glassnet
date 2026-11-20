#!/bin/bash
# Does VOCABULARY SIZE alone break 16-step recall? Runs the certified synthetic probe at V=32, 1024, 12002.
# Predictions and falsifier are inside tools/delayed_recall_vocab.py, written before the run.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
OUT=lens/runs/VOCAB-SCALE.txt
: > "$OUT"
echo "=== vocab-scaling probe $(date '+%F %T') ===" | tee -a "$OUT"
env -u PYTHONPATH -u PYTHONHOME STEPS=12000 LR=0.2 nice -n 19 ionice -c3 taskset -c 0,1,2,3 \
  .venv-gpu/bin/python3 -u tools/delayed_recall_vocab.py 2>&1 | tail -10 | tee -a "$OUT"
echo "VOCAB-SCALE COMPLETE" | tee -a "$OUT"
