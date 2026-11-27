#!/bin/bash
# EXPRESSION FORMATION, the arm the evidence points at: train the readable model on the 97,925 chains whose every step the
# calculator verified and whose final step equals the graded answer. Nothing about the trainer, tokenizer or model changes -
# one variable: the DATA (verified chains instead of whole worked solutions).
#
# PREDICTION: held-out next-token accuracy on chain text >= 55.00% (the same model on the full corpus reached 36-37%) because the
# target is formulaic, and the model should be able to emit 'a op b = result' lines.
# FALSIFIER: under 40.00% means the model cannot even imitate a verified chain, and the readability/concept layer is the blocker
# rather than the data.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)" || exit 1
cd "$ROOT" || exit 1
unset PYTHONPATH PYTHONHOME
export PYTHONPATH="$ROOT:$ROOT/lens/scripts:$ROOT/lens/runs/_tmp"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export CHAT_DATA_DIR="$ROOT/data/math/prepared_chains"
export TC_CONCEPTS="chat_concepts_maths"
echo "=== TRAIN expression formation on VERIFIED chains ==="; date '+%H:%M:%S'
nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/runs/_tmp/train_chat_prefix3.py \
  --d 512 --window 32 --epochs 10 --lr-decay 0.7 --batch 128 --device gpu \
  --assistant-only --seed 0 --out math_chains --max-windows 900000
echo "TRAIN EXIT=$?"; date '+%H:%M:%S'
echo "=== EVAL ==="
EVAL_W=32 EVAL_MAXNEW=120 EVAL_BATCH=50 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/eval_math500.py \
  lens/runs/chat/math_chains_ep10.npz data/math/prepared_chains
echo "EVAL EXIT=$?"; date '+%H:%M:%S'; touch lens/runs/TRAIN-CHAINS-DONE
