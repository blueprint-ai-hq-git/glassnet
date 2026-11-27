#!/bin/bash
# The fully readable model (no direct route) was UNDER-TRAINED: VAL ppl 48.26 after 3 epochs at a constant 0.4, against 21-37 for
# models that had the bypass. If transparency costs only because the readable path was starved, more epochs at a decaying lr should
# narrow the gap. This is the same one-variable test that the budget arm used on the other architecture.
# PREDICTION: in-domain answers rise from 2.7% to at least 4.5% while the named route still supplies 100% of the decision.
# FALSIFIER: if it stays under 3.5%, a fully readable model cannot carry this task at this size and the next move is structural
# (more concepts, or a bounded direct route that keeps labels honest).
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
export PYTHONPATH="/run/media/yahya/HARD DISK 4/GlassNet:/run/media/yahya/HARD DISK 4/GlassNet/lens/scripts:/run/media/yahya/HARD DISK 4/GlassNet/lens/runs/_tmp"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export CHAT_DATA_DIR="/run/media/yahya/HARD DISK 4/GlassNet/data/math/prepared_v2"
export TC_CONCEPTS="chat_concepts_maths"
echo "=== READABLE MODEL, LONGER BUDGET: 10 epochs, lr decay, NO direct route ==="; date '+%H:%M:%S'
nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/runs/_tmp/train_chat_prefix3.py \
  --d 512 --window 32 --epochs 10 --lr-decay 0.7 --batch 128 --device gpu \
  --assistant-only --seed 0 --out math_readable --max-windows 900000
echo "TRAIN EXIT=$?"; date '+%H:%M:%S'
for ep in 5 10; do
  echo "=== EVAL ep$ep ==="
  EVAL_W=32 EVAL_MAXNEW=120 EVAL_BATCH=50 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/eval_math500.py lens/runs/chat/math_readable_ep$ep.npz data/math/prepared_v2
  echo "FOR_N=4000"; FOR_N=4000 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/forensics_math_model.py lens/runs/chat/math_readable_ep$ep.npz
done
