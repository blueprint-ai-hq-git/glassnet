#!/bin/bash
# Run 9: direct path + state decorrelation + OUR OWN readout normalisation (RMS with a per-unit learned gain).
# Gradient gate before use: norm off 1.684e-10 unchanged, norm on 9.800e-09 (bar 1e-6).
# taskset -c 4,5,6,7: sober/Roblox is running (2026-11-17 14:00), so half the cores stay free for it; the GPU stays with GlassNet per the
# 2026-10-02 rule, which only cs2 blocks.
# CK_PREFIX is per-run: sharing a prefix silently deletes another run's checkpoints.
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
env -u PYTHONPATH -u PYTHONHOME CK_PREFIX=scan9 BATCH=32 STEPS=1500 TARGET_RADIUS=0.9 DEC_LAMBDA=0.5 \
  READOUT_NORM=1 LOG=lens/runs/SCAN-RUN9.txt taskset -c 4,5,6,7 nice -n 19 ionice -c3 \
  .venv-gpu/bin/python3 -u lens/scripts/train_scan9.py 2>&1 | tee -a /dev/null
# NOTE: the trainer writes the log itself via LOG=, so redirecting stdout into the SAME file doubled every line
# (2026-11-17, observed: every line appeared twice). stdout now goes nowhere; LOG= is the single writer.
