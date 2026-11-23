#!/bin/bash
# 250K CONTEXT RUN (2026-11-23 11:30) - his call: 250,000 tokens instead of 2M, for speed and throughput.
# Memory at 250K: 250,000 slots x 128 dims x 2 bytes = 64 MB, plus the ring and summary. FIXED.
# Throttle that actually holds: ONE core, BLAS/OMP single-threaded, nice 19, idle IO class.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUPY_GPU_MEMORY_LIMIT=1200000000
nice -n 19 ionice -c3 taskset -c 11 \
  .venv-gpu/bin/python3 -u lens/stream_train.py \
  lens/runs/chat/ship_gpu_d128.npz \
  --doc-tokens 250000 --device gpu --decay 0.9 >> lens/runs/RUN-250K.out 2>&1
echo "250K COMPLETE" >> lens/runs/RUN-250K.out
