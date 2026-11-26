#!/bin/bash
# MEMORISATION GATE - can the architecture fit 200 worked solutions? Prediction on record in tools/prep_math_mini.py.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
export PYTHONPATH="/run/media/yahya/HARD DISK 4/GlassNet:/run/media/yahya/HARD DISK 4/GlassNet/lens/scripts:/run/media/yahya/HARD DISK 4/GlassNet/lens/runs/_tmp"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
echo "=== PREP MINI ==="; date '+%H:%M:%S'
nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/prep_math_mini.py
echo "PREP EXIT=$?"
echo "=== TRAIN TO MEMORISE, 40 epochs on 200 solutions ==="; date '+%H:%M:%S'
export CHAT_DATA_DIR="/run/media/yahya/HARD DISK 4/GlassNet/data/math/mini"
nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/runs/_tmp/train_chat_prefix3.py \
  --d 512 --window 32 --epochs 40 --batch 64 --direct --direct-mode tied --device gpu \
  --seed 0 --out math_memorise --max-windows 200000
echo "TRAIN EXIT=$?"; date '+%H:%M:%S'
