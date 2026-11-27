#!/bin/bash
# VOCABULARY ARM. One variable against glassnet-english: vocabulary 32,000 instead of 12,000, everything else identical
# (spaces kept, d512, window 64, 6 epochs, seed 0, same concept layer).
# PREDICTION: the model's own generated tokens stop containing <unk> and stop being pure repetition; held-out per-token accuracy
# beats 21.49 pc.
# FALSIFIER: if generation is still repetitive salad at 0.56 pc UNK, then vocabulary was not the blocker and the 512-wide
# architecture or the training recipe is.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)" || exit 1
cd "$ROOT" || exit 1
unset PYTHONPATH PYTHONHOME
export PYTHONPATH="$ROOT:$ROOT/lens/scripts:$ROOT/lens/runs/_tmp"
export CD_KEEP_SPACE=1
export CD_VOCAB=32000
export CHAT_DATA_DIR="$ROOT/data/chat/prepared_sp32"
export TC_CONCEPTS="chat_concepts"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
echo "=== VOCABULARY ARM: 32k, spaces kept ==="; date '+%H:%M:%S'
nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/runs/_tmp/train_chat_prefix3.py \
  --d 512 --window 64 --epochs 6 --lr-decay 0.8 --batch 64 --device gpu \
  --assistant-only --seed 0 --out english_sp32 --max-windows 400000 --report-sample 3
echo "TRAIN EXIT=$?"; date '+%H:%M:%S'; touch lens/runs/TRAIN-SP32-DONE
