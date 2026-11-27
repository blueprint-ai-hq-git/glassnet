#!/bin/bash
# THE ENGLISH ARM. One variable against every previous chat run: the tokeniser keeps SPACES, so the model can actually write words
# separated by spaces. Same 512-wide readable model, same concept layer, same recipe.
# PREDICTION: held-out samples are readable English with correct word spacing, and per-token accuracy beats the no-space corpus.
# FALSIFIER: samples that are word salad means the tokeniser was not the blocker and English is a model problem after all.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)" || exit 1
cd "$ROOT" || exit 1
unset PYTHONPATH PYTHONHOME
export PYTHONPATH="$ROOT:$ROOT/lens/scripts:$ROOT/lens/runs/_tmp"
export CD_KEEP_SPACE=1
export CHAT_DATA_DIR="$ROOT/data/chat/prepared_sp"
export TC_CONCEPTS="chat_concepts"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
echo "=== ENGLISH ARM: tokeniser keeps spaces ==="; date '+%H:%M:%S'
nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/runs/_tmp/train_chat_prefix3.py \
  --d 512 --window 64 --epochs 6 --lr-decay 0.8 --batch 64 --device gpu \
  --assistant-only --seed 0 --out english_sp --max-windows 400000 --report-sample 3
echo "TRAIN EXIT=$?"; date '+%H:%M:%S'; touch lens/runs/TRAIN-ENGLISH-DONE
