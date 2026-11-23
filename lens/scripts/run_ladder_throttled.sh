#!/bin/bash
# THROTTLED GPU RUN (2026-11-23 11:15) - his instruction: use the GPU, but do not wreck his video.
# Throttle: 2 cores only (of 12), nice 19, ionice idle class, cupy memory pool capped so the card is never saturated.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
export CUPY_GPU_MEMORY_LIMIT=1610612736   # 1.5 GB in BYTES - cupy parses an integer, "1500MB" is rejected
nice -n 19 ionice -c3 taskset -c 10,11 \
  .venv-gpu/bin/python3 -u lens/stream_train.py \
  lens/runs/chat/ship_gpu_d128.npz \
  --doc-tokens 100000 1000000 2000000 --device gpu --decay 0.9 >> lens/runs/LADDER-GPU.out 2>&1
echo "THROTTLED LLADDER COMPLETE" >> lens/runs/LADDER-GPU.out
