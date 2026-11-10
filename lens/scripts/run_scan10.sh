#!/bin/bash
# Run 10: readout normalisation + decorrelation as a SOFT BARRIER at a target cosine.
# Run 8 measured a constant penalty only damping the drift (cosine 0.17 -> 0.40 at a steady ~0.00030/step), so
# this costs nothing while states are healthy and bites when they are not. Gradient gate: 2.420e-07 when the
# barrier is strongly active, 1.684e-10 when inactive, existing paths unchanged.
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
env -u PYTHONPATH -u PYTHONHOME CK_PREFIX=scan10 BATCH=32 STEPS=1500 TARGET_RADIUS=0.9 DEC_LAMBDA=2.0 \
  DEC_TARGET=0.20 READOUT_NORM=1 LOG=lens/runs/SCAN-RUN10.txt nice -n 19 ionice -c3 \
  .venv-gpu/bin/python3 -u lens/scripts/train_scan10.py >> lens/runs/SCAN-RUN10.txt 2>&1
