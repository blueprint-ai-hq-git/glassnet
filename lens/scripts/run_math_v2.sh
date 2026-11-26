#!/bin/bash
# MATHS MODEL, SECOND ATTEMPT, with the two faults fixed:
#  1. validation split by ORIGINAL QUESTION (99.5% of the first run's val rows had a paraphrase of themselves in train)
#  2. same trainer, same tokenizer, window 32
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
export PYTHONPATH="/run/media/yahya/HARD DISK 4/GlassNet:/run/media/yahya/HARD DISK 4/GlassNet/lens/scripts:/run/media/yahya/HARD DISK 4/GlassNet/lens/runs/_tmp"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
echo "=== PREP v2 (group split) ==="; date '+%H:%M:%S'
nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/prep_math_corpus_v2.py
echo "PREP EXIT=$?"
echo "=== TRAIN v2 ==="; date '+%H:%M:%S'
export CHAT_DATA_DIR="/run/media/yahya/HARD DISK 4/GlassNet/data/math/prepared_v2"
nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/runs/_tmp/train_chat_prefix3.py \
  --d 512 --window 32 --epochs 3 --batch 128 --direct --direct-mode tied --device gpu \
  --seed 0 --out math_explain_v2 --max-windows 900000
echo "TRAIN EXIT=$?"; date '+%H:%M:%S'
