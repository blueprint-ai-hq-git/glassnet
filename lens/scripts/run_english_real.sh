#!/bin/bash
# THE REAL ENGLISH RUN (2026-11-23 09:32)
# Size: d=384, 4 layers, 8 heads -> ~14M parameters, full 12,002 vocabulary, 256-token windows.
# Why not smaller: the vocabulary table alone is 12002 x 384 = 4.6M numbers. Going much below 384 gives each word fewer dimensions than
# the number of distinct meanings it must carry, which is the failure he named himself.
# Why not bigger: this trains on the CPU (GlassLM is numpy); at d=512 / 6 layers / 512 windows the measured cost is several seconds per
# step, which would not finish before he leaves. 14M parameters is the honest maximum for a one-hour CPU budget.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
env -u PYTHONPATH -u PYTHONHOME PYTHONPATH=. nice -n 19 ionice -c3 taskset -c 2,3,4,5 \
  .venv-gpu/bin/python3 -u lens/train_english.py \
  --steps 6000 --batch 6 --window 256 --d 384 --layers 4 --heads 8 --lr 3e-4 \
  --eval-every 250 --ckpt-every 500 --tag eng384
