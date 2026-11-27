#!/bin/bash
# EPOCHS ON BPE. The overfit point MOVED with the tokeniser: on the word corpus VAL ppl bottomed at epoch 6 (247.05) and rose to
# 322.75 by epoch 20, but on the BPE corpus VAL ppl was STILL FALLING at the last epoch (182.49 -> 147.45 -> 131.26 -> 125.83 ->
# 123.94), so 6 epochs was chosen for the old corpus and is probably stopping this one early.
# PREDICTION: VAL ppl below 60.00 (from 70.19 at 6 epochs) and every epoch improving to the end, i.e. no overfit yet.
# FALSIFIER: VAL ppl turning upward before epoch 12 means the same overfit point applies and 6 epochs was already right.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)" || exit 1
cd "$ROOT" || exit 1
unset PYTHONPATH PYTHONHOME
export PYTHONPATH="$ROOT:$ROOT/lens/scripts:$ROOT/lens/runs/_tmp"
export CHAT_DATA_DIR="$ROOT/data/chat/prepared_bpe"
export TC_CONCEPTS="chat_concepts_wide"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
echo "=== BPE EPOCHS: 12 epochs ==="; date '+%H:%M:%S'
nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/runs/_tmp/train_chat_prefix3.py \
  --d 512 --window 128 --epochs 12 --lr-decay 0.9 --batch 32 --device gpu \
  --assistant-only --seed 0 --out english_bpe12 --max-windows 400000 --report-sample 3
echo "TRAIN EXIT=$?"; date '+%H:%M:%S'; touch lens/runs/BPE12-DONE
