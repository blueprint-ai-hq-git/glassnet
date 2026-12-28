#!/bin/bash
# run_twin_k_sweep.sh - CPU-only inference probe: val CE of the 100M glass ckpt vs top-k at inference
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
exec nice -n 19 ionice -c3 /home/yahya/hermes-env/bin/python lens/scripts/twin_k_sweep.py \
  > lens/runs/TWIN-K-SWEEP.log 2>&1
