#!/bin/bash
# STRONGER ENGLISH RUN (2026-11-23 10:20). The first attempt printed INVALID_INSTRUMENT - it did not beat the 16.82% baseline at
# d=128 / 4 epochs, and the guard refused to call that learning. Correct behaviour, useless result. This run gives it real capacity.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
env -u PYTHONPATH -u PYTHONHOME PYTHONPATH=. nice -n 19 ionice -c3 taskset -c 2,3,4,5 \
  .venv-gpu/bin/python3 -u lens/width_trained.py --windows 40000 --window 32 --vocab-cap 2000 --epochs 12 --d 256
