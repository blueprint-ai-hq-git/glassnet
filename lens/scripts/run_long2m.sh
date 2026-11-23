#!/bin/bash
# THE 2M-WINDOW TALKING MODEL (2026-11-23). Streams 2,000,000 tokens per pass through the three memory tiers.
# Window 256, d=320, 4 layers -> about 9M parameters with the full 12,002 vocabulary.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
env -u PYTHONPATH -u PYTHONHOME PYTHONPATH=. nice -n 19 ionice -c3 taskset -c 2,3,4,5 \
  .venv-gpu/bin/python3 -u lens/train_long.py --steps 3000 --batch 4 --window 256 --d 320 --layers 4 --heads 8 \
  --lr 3e-4 --slots 8192 --stream-tokens 2000000 --seed 0 --tag long2m
