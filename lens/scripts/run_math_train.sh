#!/bin/bash
# TRAIN THE MATHS MODEL ON WORKED SOLUTIONS, using the same trainer and tokenizer as the talking model.
# Training data: MetaMathQA only (MIT). MATH-500 is never read here - it is the benchmark.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2

echo "=== STEP 1: build the maths corpus %s ==="
date '+%Y-%m-%d %H:%M:%S'
nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/prep_math_corpus.py
PREP=$?
echo "PREP EXIT=$PREP"
[ "$PREP" -ne 0 ] && { echo "prep failed, not training"; exit 1; }

echo "=== STEP 2: train the concept-layer model on it %s ==="
date '+%Y-%m-%d %H:%M:%S'
export CHAT_DATA_DIR="/run/media/yahya/HARD DISK 4/GlassNet/data/math/prepared"
nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/runs/_tmp/train_chat_prefix3.py \
  --d 512 --epochs 3 --batch 128 --direct --direct-mode tied --device gpu \
  --seed 0 --out math_explain --max-windows 900000
echo "TRAIN EXIT=$?"
date '+%Y-%m-%d %H:%M:%S'
