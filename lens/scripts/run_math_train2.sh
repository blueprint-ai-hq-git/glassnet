#!/bin/bash
# TRAIN ONLY - the corpus is already built (31,117,350 tokens, 149,936 worked solutions, 0.253% UNK).
# The trainer imports sibling modules from lens/runs/_tmp, so that directory goes on PYTHONPATH. lens/ itself must NOT go on
# PYTHONPATH: lens/cuda shadows the real cuda-python package and that has cost this project runs before.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
export PYTHONPATH="/run/media/yahya/HARD DISK 4/GlassNet:/run/media/yahya/HARD DISK 4/GlassNet/lens/scripts:/run/media/yahya/HARD DISK 4/GlassNet/lens/runs/_tmp"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export CHAT_DATA_DIR="/run/media/yahya/HARD DISK 4/GlassNet/data/math/prepared"
echo "=== TRAIN MATHS EXPLAINER %s ==="
date '+%Y-%m-%d %H:%M:%S'
nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/runs/_tmp/train_chat_prefix3.py \
  --d 512 --window 32 --epochs 3 --batch 128 --direct --direct-mode tied --device gpu \
  --seed 0 --out math_explain --max-windows 900000
echo "TRAIN EXIT=$?"
date '+%Y-%m-%d %H:%M:%S'
