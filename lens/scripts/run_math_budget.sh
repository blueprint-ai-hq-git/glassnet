#!/bin/bash
# BUDGET AND SCHEDULE ONLY, back at the better window. Everything else identical to math_explain_v2 (which scored 2.4% / 2.0%):
# same corpus, same vocab, same d=512, same window 32. Changed: 10 epochs instead of 3, and lr decaying 0.7 per epoch instead of a
# constant 0.4 - the constant lr is what diverged at window 128 (VAL ppl 38.29 -> 72.06).
# PREDICTION: in-domain held-out answer accuracy rises from 2.0% to at least 5%. FALSIFIER: under 3.0%.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
export PYTHONPATH="/run/media/yahya/HARD DISK 4/GlassNet:/run/media/yahya/HARD DISK 4/GlassNet/lens/scripts:/run/media/yahya/HARD DISK 4/GlassNet/lens/runs/_tmp"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export CHAT_DATA_DIR="/run/media/yahya/HARD DISK 4/GlassNet/data/math/prepared_v2"
echo "=== TRAIN BUDGET ARM: window 32, 10 epochs, lr decay 0.7 ==="; date '+%H:%M:%S'
nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/runs/_tmp/train_chat_prefix3.py \
  --d 512 --window 32 --epochs 10 --lr-decay 0.7 --batch 128 --direct --direct-mode tied --device gpu \
  --seed 0 --out math_budget --max-windows 900000
echo "TRAIN EXIT=$?"; date '+%H:%M:%S'
