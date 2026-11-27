#!/bin/bash
# CONTEXT ARM. Two data-side falsifiers have now fired in a row (32k vocab: accuracy 21.49 -> 20.91; +17 pc data: 21.49 -> 20.09),
# and >6 epochs overfits (VAL ppl 247.05 at ep 6 -> 322.75 at ep 20). So data and epochs are exhausted and the model is the
# constraint. The model has 6,335,077 params against a 50M budget and there is no depth flag, so the cheapest capacity lever that
# needs NO code change is context: window 64 -> 128 on the corpus that scored BEST (the 12k space corpus).
# PREDICTION: ASST per-token accuracy >= 24.00 pc (was 21.49 at window 64).
# FALSIFIER: under 21.00 pc means context is not the lever either and the architecture needs depth, which is a code change.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)" || exit 1
cd "$ROOT" || exit 1
unset PYTHONPATH PYTHONHOME
export PYTHONPATH="$ROOT:$ROOT/lens/scripts:$ROOT/lens/runs/_tmp"
export CD_KEEP_SPACE=1
export CD_VOCAB=12000
export CHAT_DATA_DIR="$ROOT/data/chat/prepared_sp"
export TC_CONCEPTS="chat_concepts"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
echo "=== CONTEXT ARM: window 128 ==="; date '+%H:%M:%S'
nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/runs/_tmp/train_chat_prefix3.py \
  --d 512 --window 128 --epochs 6 --lr-decay 0.8 --batch 32 --device gpu \
  --assistant-only --seed 0 --out english_w128 --max-windows 400000 --report-sample 3
echo "TRAIN EXIT=$?"; date '+%H:%M:%S'; touch lens/runs/TRAIN-W128-DONE
