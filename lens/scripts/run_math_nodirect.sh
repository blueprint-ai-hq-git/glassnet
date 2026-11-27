#!/bin/bash
# THE FALSIFIER FIRED, so this is the architectural answer: train the SAME maths model with NO DIRECT ROUTE.
#
# Measured on math_concepts_ep3 (21 honest MATHS concepts): the named route's share of the logits went 21.3% -> 29.8% and its
# agreement with the model's answer went 8.9% -> 17.6%, while end-to-end answers did not improve (MATH-500 2.2% -> 1.4%, in-domain
# 3.0% -> 3.7%). My pre-registered falsifier was "if the concept route still supplies under 30% of the logits, the direct route is
# structural and naming alone cannot fix it". It supplied 29.8%. So the bypass is architectural.
#
# This run removes the bypass: no --direct flag at all, so the ONLY path from input to answer is the 21 named concepts.
# PREDICTION: the named route supplies 100% of the logits by construction, and end-to-end answers DROP below the 3.7% measured with
# the direct route. A drop is the expected and honest outcome: it would prove the accuracy was coming from the unreadable path.
# FALSIFIER: if accuracy stays at or above 3.7% WITHOUT the direct route, then the readable path can carry the task and the earlier
# failure was the unbounded direct route stealing the gradient - which would be the better news.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
export PYTHONPATH="/run/media/yahya/HARD DISK 4/GlassNet:/run/media/yahya/HARD DISK 4/GlassNet/lens/scripts:/run/media/yahya/HARD DISK 4/GlassNet/lens/runs/_tmp"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export CHAT_DATA_DIR="/run/media/yahya/HARD DISK 4/GlassNet/data/math/prepared_v2"
export TC_CONCEPTS="chat_concepts_maths"
echo "=== TRAIN WITH NO DIRECT ROUTE (named concepts only), window 32, 3 epochs ==="; date '+%H:%M:%S'
nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/runs/_tmp/train_chat_prefix3.py \
  --d 512 --window 32 --epochs 3 --batch 128 --device gpu \
  --assistant-only --seed 0 --out math_nodirect --max-windows 900000
echo "TRAIN EXIT=$?"; date '+%H:%M:%S'
echo "=== EVAL ==="
EVAL_W=32 EVAL_MAXNEW=120 EVAL_BATCH=50 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/eval_math500.py lens/runs/chat/math_nodirect_ep3.npz data/math/prepared_v2
echo "EVAL EXIT=$?"
echo "=== FORENSICS ==="
FOR_N=4000 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/forensics_math_model.py lens/runs/chat/math_nodirect_ep3.npz
echo "FORENSICS EXIT=$?"
