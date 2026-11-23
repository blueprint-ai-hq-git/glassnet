#!/bin/bash
# FIRST REAL ENGLISH RUN (2026-11-23 10:05). Real corpus, real baseline, no benchmark data anywhere near it.
# The guard: if the model does not beat the most-frequent-answer baseline by 2 points it prints NO_VERDICT instead of pretending.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
env -u PYTHONPATH -u PYTHONHOME PYTHONPATH=. nice -n 19 ionice -c3 taskset -c 2,3,4,5 \
  .venv-gpu/bin/python3 -u lens/width_trained.py --windows 20000 --window 32 --vocab-cap 2000 --epochs 4 --d 128
