#!/bin/bash
# COMPOSITION TEST, one variable: train on SHORT chains only (1-2 verified steps, 49,572 records).
# At n=200 verified steps fell with length (3-step 25.93 pc, 4-step 21.43, 5-step 13.33), so error compounds. If the model trained on
# short chains still cannot verify a step, the limit is capacity/learning; if it can, composition is confirmed as the limit.
# PREDICTION: >= 45.00 pc of short-chain held-out questions get at least one verified step (all-length figure was 21.50 pc).
# FALSIFIER: under 30.00 pc means short chains are no easier and capacity/learning is the limit.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)" || exit 1
cd "$ROOT" || exit 1
unset PYTHONPATH PYTHONHOME
export PYTHONPATH="$ROOT:$ROOT/lens/scripts:$ROOT/lens/runs/_tmp"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export CHAT_DATA_DIR="$ROOT/data/math/prepared_short"
export TC_CONCEPTS="chat_concepts_maths"
export CHAIN_METRIC_SRC="$ROOT/data/math/chains/chain_corpus_short.json"
echo "=== TRAIN on SHORT chains (1-2 steps) ==="; date '+%H:%M:%S'
nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/runs/_tmp/train_chat_prefix3.py \
  --d 512 --window 32 --epochs 10 --lr-decay 0.7 --batch 128 --device gpu \
  --assistant-only --seed 0 --out math_short --max-windows 900000 --report-gen 200
echo "TRAIN EXIT=$?"; date '+%H:%M:%S'; touch lens/runs/TRAIN-SHORT-DONE
