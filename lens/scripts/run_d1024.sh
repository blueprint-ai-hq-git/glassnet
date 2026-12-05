#!/bin/bash
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"   # resolved from this file, no machine path
# THE FIRST 50M-CLASS MODEL (2026-11-13 17:20) - width, with the one pathway that actually contributes.
#
# WHAT DECIDES THE SHAPE, all measured today:
#   - the direct pathway (dmix) is worth +18.33 points of language accuracy on the trained model and 4.4-5.5 points at every epoch of
#     training if it is missing (docs/PARAM-DIRECT-MATTERS.md). It contributes only when route is OFF.
#   - route and direct must stay mutually exclusive: wiring the term into the route costs 82.8 points of copy, and when route is on the
#     term is discarded anyway (docs/ROUTE-VS-DIRECT-VERDICT.md).
#   - so the 50M shape is the plain shape, wider, with the direct pathway: d=1024, direct-mode tied, NO route.
#       emb 12002x1024 = 12.29M | dmix (1024*32)x1024 = 33.55M | concept+answer ~1.85M  -> about 47.7M parameters
#
# REFERENCE, same recipe at d=512: matched_d512_s0 = 19.69 / 24.26 / 25.52 by position at epochs 1/2/3 (lens/runs/MATCHED-D512.txt).
#
# PREDICTION, WRITTEN BEFORE THE RUN: d1024 reaches at least 28.0% by position at epoch 3, i.e. width buys at least +2.5 points over
# d512 while staying under the 50M parameter limit (printed parameter count must be < 50,000,000).
# FALSIFIER: at or below 25.52% means width buys nothing measurable here, and the 50M budget should go somewhere other than the
# embedding and the direct path - which would contradict the ablation ranking and need explaining.
#
# Cost: d1024 is ~4x the compute of d512. Checkpoints are written every epoch, so nothing is lost if this is interrupted.
cd "$ROOT" || exit 1
unset PYTHONPATH PYTHONHOME
export OPENBLAS_NUM_THREADS=2
mkdir -p logs/d1024
while pgrep -f "train_chat.py" > /dev/null; do sleep 20; done
CHAT_DATA_DIR="$PWD/data/chat/prepared_mix_ctrl_honest" taskset -c 2,3 nice -n 19 ionice -c3 \
  .venv-gpu/bin/python3 -u lens/scripts/train_chat.py --d 1024 --window 32 --epochs 3 --batch 512 \
  --lr 0.4 --lr-decay 0.5 --lam-concept 0.3 --lam-act 0.0 --seed 0 --device gpu --assistant-only \
  --train-turn-end --direct --direct-mode tied --max-windows 2000000 \
  --split-file "$PWD/data/chat/prepared_mix_ctrl_honest/split_matched_v1.npy" \
  --out d1024_s0 > logs/d1024/d1024_s0.log 2>&1
echo "d1024 rc=$?"
echo "D1024 COMPLETE"
