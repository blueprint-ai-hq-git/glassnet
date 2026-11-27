#!/bin/bash
# UNDERTRAINING TEST. The short-chain arm scored WORSE (8.50 pc verified) than the all-length arm scored at 3-step chains (25.93 pc),
# and it had half the data - so data/epochs, not composition, is what moved. This continues the ALL-LENGTH model from epoch 10 to 40
# with the same recipe and data, and asks the trainer itself for the same metric.
# PREDICTION: >= 1 verified step rises from 21.50 pc to >= 35.00 pc.
# FALSIFIER: under 25.00 pc means more epochs do not help either and something structural caps this architecture at ~a fifth.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)" || exit 1
cd "$ROOT" || exit 1
export PYTHONPATH="$ROOT:$ROOT/lens/scripts:$ROOT/lens/runs/_tmp"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export CHAT_DATA_DIR="$ROOT/data/math/prepared_chains"
export TC_CONCEPTS="chat_concepts_maths"
export CHAIN_METRIC_SRC="$ROOT/data/math/chains/chain_corpus.json"
echo "=== CONTINUE the all-length chain model, epochs 11-40 ==="; date '+%H:%M:%S'
nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/runs/_tmp/train_chat_prefix3.py \
  --d 512 --window 32 --epochs 40 --lr-decay 0.9 --batch 128 --device gpu \
  --assistant-only --seed 0 --out math_chains_long --max-windows 900000 --report-gen 200 \
  --resume "$ROOT/lens/runs/chat/math_chains_ep10.npz" --resume-ep 10
echo "TRAIN EXIT=$?"; date '+%H:%M:%S'; touch lens/runs/TRAIN-LONG-DONE
