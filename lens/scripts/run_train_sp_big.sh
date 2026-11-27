#!/bin/bash
# DATA-VOLUME ARM. Epochs arm concluded: 20 epochs overfits (best VAL ppl 247.05 at epoch 6, then 322.75 by epoch 20) but it did
# lift ASST per-token accuracy 21.49 -> 28.66 pc and killed the repetition loops (REPEAT-RATE 0.0 pc). So the recipe is fine at
# ~6 epochs and the binding constraint is DATA. This arm adds oasst2 english human conversations: +17 pc tokens.
# PREDICTION: ASST accuracy >= 30.00 pc at the same 6 epochs (was 21.49 at 6 epochs on the smaller corpus).
# FALSIFIER: under 24.00 pc means +17 pc data did not help and the 6.7M-parameter model, not the data, is the ceiling.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)" || exit 1
cd "$ROOT" || exit 1
unset PYTHONPATH PYTHONHOME
export PYTHONPATH="$ROOT:$ROOT/lens/scripts:$ROOT/lens/runs/_tmp"
export CD_KEEP_SPACE=1
export CD_EXTRA=1
export CD_VOCAB=12000
export CHAT_DATA_DIR="$ROOT/data/chat/prepared_sp_big"
export TC_CONCEPTS="chat_concepts"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
echo "=== DATA-VOLUME ARM: 16.7M tokens, 91,772 conversations ==="; date '+%H:%M:%S'
nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/runs/_tmp/train_chat_prefix3.py \
  --d 512 --window 64 --epochs 6 --lr-decay 0.8 --batch 64 --device gpu \
  --assistant-only --seed 0 --out english_spbig --max-windows 400000 --report-sample 3
echo "TRAIN EXIT=$?"; date '+%H:%M:%S'; touch lens/runs/TRAIN-SPBIG-DONE
