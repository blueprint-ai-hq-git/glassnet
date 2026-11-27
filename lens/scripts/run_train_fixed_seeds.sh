#!/bin/bash
# REPLICATION of the corrected-corpus arm, because one seed is not a result.
# Seed 0 measured: MATH-500 11/500 = 2.2 pc (readable baseline mean 2.6 pc, range 2.2-3.2), in-domain 3.0 pc (previous readable
# seeds: 1.7, 0.7, 0.3). So in-domain moved and MATH-500 did not. This runs seeds 1 and 2 to see whether the in-domain gain holds.
# PREDICTION: in-domain >= 2.0 pc on both seeds. FALSIFIER: either seed under 1.0 pc means seed 0's 3.0 pc was noise.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)" || exit 1
cd "$ROOT" || exit 1
unset PYTHONPATH PYTHONHOME
export PYTHONPATH="$ROOT:$ROOT/lens/scripts:$ROOT/lens/runs/_tmp"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export CHAT_DATA_DIR="$ROOT/data/math/prepared_fixed"
export TC_CONCEPTS="chat_concepts_maths"
for SEED in 1 2; do
  echo "=== CORRECTED corpus, seed $SEED ==="; date '+%H:%M:%S'
  nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/runs/_tmp/train_chat_prefix3.py \
    --d 512 --window 32 --epochs 10 --lr-decay 0.7 --batch 128 --device gpu \
    --assistant-only --seed $SEED --out math_fixed_s$SEED --max-windows 900000
  echo "TRAIN EXIT=$?"
  EVAL_W=32 EVAL_MAXNEW=120 EVAL_BATCH=50 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/eval_math500.py \
    lens/runs/chat/math_fixed_s${SEED}_ep10.npz data/math/prepared_fixed
  echo "EVAL EXIT=$?"
done
date '+%H:%M:%S'; touch lens/runs/TRAIN-FIXED-SEEDS-DONE
