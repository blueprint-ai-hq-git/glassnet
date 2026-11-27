#!/bin/bash
# THE PAYOFF EXPERIMENT. Same model, same concepts, same recipe, same seeds as the 2.6% readable baseline - ONE variable changed:
# the corpus. 82,072 provably-wrong arithmetic statements were corrected by the verified calculator, and the repair passed its
# re-audit gate with 0 provably-wrong statements remaining.
#
# BASELINE TO BEAT (same architecture, original corpus): MATH-500 mean 39/1500 = 2.6 pc over 3 seeds, in-domain 0.3-0.7 pc.
# PREDICTION: in-domain >= 3.0 pc and MATH-500 >= 3.0 pc.
# FALSIFIER: both unchanged within noise means corpus corruption was NOT the binding constraint and the ceiling is elsewhere
# (planner/format, not arithmetic).
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)" || exit 1
cd "$ROOT" || exit 1
unset PYTHONPATH PYTHONHOME
export PYTHONPATH="$ROOT:$ROOT/lens/scripts:$ROOT/lens/runs/_tmp"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export CHAT_DATA_DIR="$ROOT/data/math/prepared_fixed"
export TC_CONCEPTS="chat_concepts_maths"
echo "=== TRAIN on the CORRECTED corpus, readable model (no direct route), 10 epochs ==="; date '+%H:%M:%S'
nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/runs/_tmp/train_chat_prefix3.py \
  --d 512 --window 32 --epochs 10 --lr-decay 0.7 --batch 128 --device gpu \
  --assistant-only --seed 0 --out math_fixed --max-windows 900000
echo "TRAIN EXIT=$?"; date '+%H:%M:%S'
echo "=== EVAL on the CORRECTED-corpus model ==="
EVAL_W=32 EVAL_MAXNEW=120 EVAL_BATCH=50 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/eval_math500.py \
  lens/runs/chat/math_fixed_ep10.npz data/math/prepared_fixed
echo "EVAL EXIT=$?"
FOR_N=3000 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/forensics_math_model.py lens/runs/chat/math_fixed_ep10.npz
echo "FORENSICS EXIT=$?"; date '+%H:%M:%S'; touch lens/runs/TRAIN-FIXED-DONE
