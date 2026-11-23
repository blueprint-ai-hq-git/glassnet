#!/bin/bash
# 2M-CONTEXT TRAINING + LADDER, ON THE GPU (2026-11-23 11:05)
# Uses the ship built on CUDA. Documents from 5 tokens up to 2,000,000, walked in full, with the carried concept state.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
env -u PYTHONPATH -u PYTHONHOME .venv-gpu/bin/python3 -u lens/stream_train.py \
  lens/runs/chat/ship_gpu_d128.npz \
  --doc-tokens 5 100 1000 10000 100000 1000000 2000000 --device gpu --decay 0.9 > lens/runs/LADDER-GPU.out 2>&1
echo "LADDER-GPU COMPLETE"
