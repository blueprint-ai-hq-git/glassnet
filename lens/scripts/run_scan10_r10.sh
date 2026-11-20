#!/bin/bash
# Scan 10: the SAME recipe as run 9 with ONE change - TARGET_RADIUS=1.0 instead of 0.9.
#
# Why: renorm_recurrent(p, 0.9) runs EVERY STEP and holds the recurrent matrix below spectral radius 1, so perturbations contract by
# construction. Measured on the trained model, the k=16 memory response fell from 17.81% at initialisation to 0.885% after training, and a
# post-hoc rescale to 1.0 gave a resolvable but small free-running gain (5.00% -> 6.75%, CI [+0.44, +3.38]). This arm never clamps below 1
# in the first place - the untested version. Everything else is copied verbatim from run_scan9.sh, which is the known-good invocation.
#
# CK_PREFIX=scan10_r10: distinct per-run prefix. The trainer used to hardcode scan9_ep{st}.npz and ignore CK_PREFIX, which would have
# overwritten the checkpoints behind already-measured results; that is fixed and a refuse-to-overwrite guard added (2026-11-18).
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
env -u PYTHONPATH -u PYTHONHOME CK_PREFIX=scan10_r10 BATCH=32 STEPS=1500 TARGET_RADIUS=1.0 DEC_LAMBDA=0.5 \
  READOUT_NORM=1 LOG=lens/runs/SCAN-R10-RADIUS1.txt taskset -c 4,5,6,7 nice -n 19 ionice -c3 \
  .venv-gpu/bin/python3 -u lens/scripts/train_scan9.py 2>&1 | tee -a /dev/null
