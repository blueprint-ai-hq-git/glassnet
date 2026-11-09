#!/bin/bash
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
env -u PYTHONPATH -u PYTHONHOME BATCH=32 STEPS=1500 TARGET_RADIUS=0.9 LOG=lens/runs/SCAN-RUN7.txt \
  nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/scripts/train_scan7.py >> lens/runs/SCAN-RUN7.txt 2>&1
