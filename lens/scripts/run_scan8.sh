#!/bin/bash
# direct path + state decorrelation. CK_PREFIX is per-run: sharing a prefix silently deletes the other run.
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
env -u PYTHONPATH -u PYTHONHOME CK_PREFIX=scan8 BATCH=32 STEPS=1500 TARGET_RADIUS=0.9 DEC_LAMBDA=0.5 \
  LOG=lens/runs/SCAN-RUN8.txt nice -n 19 ionice -c3 \
  .venv-gpu/bin/python3 -u lens/scripts/train_scan8.py >> lens/runs/SCAN-RUN8.txt 2>&1
