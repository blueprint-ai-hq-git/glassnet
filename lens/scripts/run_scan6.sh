#!/bin/bash
# CK_PREFIX is pinned to the run label. Root cause of the 2026-11-09 overwrite: the prefix was hardcoded
# to scan5, so this run wrote its checkpoints over run 5's files. A run must never share a prefix.
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
env -u PYTHONPATH -u PYTHONHOME CK_PREFIX=scan6 BATCH=32 STEPS=6000 TARGET_RADIUS=0.9 \
  LOG=lens/runs/SCAN-RUN6.txt nice -n 19 ionice -c3 \
  .venv-gpu/bin/python3 -u lens/scripts/train_scan5.py >> lens/runs/SCAN-RUN6.txt 2>&1
