#!/bin/bash
# TRAIN WITH THE DIRECT TERM INSIDE THE ROUTE (2026-11-13 15:45) - the arm the ordering finding requires.
#
# MEASURED: with route on, forward() captured the route base BEFORE the direct path contributed, so dmix was computed and discarded
# (drift exactly 0.0000; zeroing it changes language accuracy by 0.00). On the route-OFF model the same tensor is worth +18.33 points,
# and training without it at all costs 4.4-5.5 points at every epoch (docs/PARAM-DIRECT-MATTERS.md). Retrofitting the fix onto a
# route-on checkpoint collapses accuracy 14.75% -> 0.25%, because its dmix was frozen at initialisation - so the only valid test is to
# TRAIN with the corrected ordering (docs/ROUTE-FIX-NEEDS-RETRAIN.md).
#
# THE SWITCH: GLASSNET_ROUTE_DIRECT=1 makes the route base include the direct term. OFF by default and verified to leave existing
# checkpoints bit-identical in behaviour (14.75% either with the switch off or with the old code).
#
# ARMS (d512, 3 epochs, same recipe as run_matched_d512.sh, matched split):
#   fixed_d512_s0   route ON, direct ON, GLASSNET_ROUTE_DIRECT=1   -> can the model use both pathways?
#   reference       matched_d512_s0 = 19.69 / 24.26 / 25.52 by position (route OFF, direct ON, dmix working normally)
#
# PREDICTION, WRITTEN BEFORE THE RUN: (1) the trained model's dmix moves (non-zero drift against its initialisation) because the term
# now reaches the output; (2) epoch-3 accuracy by position is at least 25.5%, i.e. enabling the direct term inside the route does not
# cost anything against the reference that did not use route at all; (3) 27.0% or better would make it a win rather than a tie.
# FALSIFIER: below 23.0% means combining route with direct during training is harmful and the correct conclusion is to keep them
# mutually exclusive - then `route` stays a switch that disables the direct pathway, and the 50M design uses direct WITHOUT route.
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
export OPENBLAS_NUM_THREADS=2
mkdir -p logs/routearm
while pgrep -f "train_chat.py" > /dev/null; do sleep 20; done
CHAT_DATA_DIR="$PWD/data/chat/prepared_mix_ctrl_honest" GLASSNET_ROUTE_DIRECT=1 taskset -c 2,3 nice -n 19 ionice -c3 \
  .venv-gpu/bin/python3 -u lens/scripts/train_chat.py --d 512 --window 32 --epochs 3 --batch 1024 \
  --lr 0.4 --lr-decay 0.5 --lam-concept 0.3 --lam-act 0.0 --seed 0 --device gpu --assistant-only \
  --train-turn-end --direct --direct-mode tied --max-windows 2000000 \
  --split-file "$PWD/data/chat/prepared_mix_ctrl_honest/split_matched_v1.npy" \
  --out fixed_d512_s0 > logs/routearm/fixed_s0.log 2>&1
echo "routearm rc=$?"
echo "ROUTEARM COMPLETE"
