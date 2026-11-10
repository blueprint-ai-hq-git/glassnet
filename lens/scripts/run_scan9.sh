#!/bin/bash
# Run 9: direct path + state decorrelation + OUR OWN readout normalisation (RMS with a per-unit learned gain).
# Gradient gate before use: norm off 1.684e-10 unchanged, norm on 9.800e-09 (bar 1e-6).
# CK_PREFIX is per-run: sharing a prefix silently deletes another run's checkpoints.
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
env -u PYTHONPATH -u PYTHONHOME CK_PREFIX=scan9 BATCH=32 STEPS=1500 TARGET_RADIUS=0.9 DEC_LAMBDA=0.5 \
  READOUT_NORM=1 LOG=lens/runs/SCAN-RUN9.txt nice -n 19 ionice -c3 \
  .venv-gpu/bin/python3 -u lens/scripts/train_scan9.py >> lens/runs/SCAN-RUN9.txt 2>&1
