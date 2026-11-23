#!/bin/bash
# ONE MODEL, FOUR OPERATORS (2026-11-23 08:55). The operator arrives as a token, so the same weights do all four; the app reads
# op_tokens/bigits from the model file and draws the matching buttons. Nothing is per-operation in the app.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
env -u PYTHONPATH -u PYTHONHOME PYTHONPATH=. nice -n 19 ionice -c3 taskset -c 6,7 \
  .venv-gpu/bin/python3 -u lens/compose.py --steps 12000 --batch 32 --d 64 --layers 2 --heads 4 --lr 0.02 --seed 0 --n-eval 400
