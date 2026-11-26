#!/bin/bash
# WINDOW 32 -> 128. The memorisation gate proved capacity is not the wall (100% train acc on 200 solutions) while free-running
# answers were 2.0%, because a 32-token window cannot see a median-41-word question.
# PREDICTION: in-domain held-out answer accuracy rises from 2.0% to at least 8%. FALSIFIER: under 4%.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
export PYTHONPATH="/run/media/yahya/HARD DISK 4/GlassNet:/run/media/yahya/HARD DISK 4/GlassNet/lens/scripts:/run/media/yahya/HARD DISK 4/GlassNet/lens/runs/_tmp"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export CHAT_DATA_DIR="/run/media/yahya/HARD DISK 4/GlassNet/data/math/prepared_v2"
echo "=== TRAIN WINDOW 128 %s ==="; date '+%H:%M:%S'
nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/runs/_tmp/train_chat_prefix3.py \
  --d 512 --window 128 --epochs 3 --batch 64 --direct --direct-mode tied --device gpu \
  --seed 0 --out math_w128 --max-windows 900000
echo "TRAIN EXIT=$?"; date '+%H:%M:%S'
