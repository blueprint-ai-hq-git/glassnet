#!/bin/bash
# EPOCHS ARM. The vocabulary falsifier fired: at 0.56 pc UNK the model still writes "the the the the", and per-token accuracy
# actually fell (20.91 vs 21.49 pc), so vocabulary is NOT the blocker. Before touching architecture, test the cheapest remaining
# recipe lever: training volume. The 6-epoch run was still improving every epoch (VAL ppl 415 -> 327 -> 283 -> 273 -> 259 -> 253),
# so it was nowhere near converged. Same 12k space corpus (which scored BETTER than 32k), greedy decoding unchanged, 20 epochs.
# PREDICTION: ASST per-token accuracy >= 30.00 pc (from 21.49) and repeat-rate falls below 40 pc.
# FALSIFIER: accuracy under 25 pc or repeat-rate above 60 pc means volume is not it either and the 512-wide architecture is.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)" || exit 1
cd "$ROOT" || exit 1
unset PYTHONPATH PYTHONHOME
export PYTHONPATH="$ROOT:$ROOT/lens/scripts:$ROOT/lens/runs/_tmp"
export CD_KEEP_SPACE=1
export CHAT_DATA_DIR="$ROOT/data/chat/prepared_sp"
export TC_CONCEPTS="chat_concepts"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
echo "=== EPOCHS ARM: 20 epochs on the 12k space corpus ==="; date '+%H:%M:%S'
nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/runs/_tmp/train_chat_prefix3.py \
  --d 512 --window 64 --epochs 20 --lr-decay 0.9 --batch 64 --device gpu \
  --assistant-only --seed 0 --out english_sp20 --max-windows 400000 --report-sample 3
echo "TRAIN EXIT=$?"; date '+%H:%M:%S'; touch lens/runs/TRAIN-SP20-DONE
