#!/bin/bash
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"   # resolved from this file, no machine path
# ROUTE WITH AND WITHOUT THE DIRECT TERM, PAIRED IN ONE SCRIPT (2026-11-13 16:40)
#
# TWO OF MY OWN MISTAKES LED HERE, both caught by reading the artifact:
#  1. run_route_arm.sh passed --direct but train_chat.py has no --route flag at all -> it was a reference replication.
#  2. run_route_copy.sh passed --route-gate but NOT --pointer --pointer-qk, so no pointer existed and copy accuracy was 0.0 on both
#     taught and held-out from step 500 - impossible for a copy task. Every earlier route-gate arm in this repo passes
#     "--pointer --pointer-qk --route-gate --unset-pointer-only", which is what this script copies exactly.
#
# Running BOTH orderings in ONE script with identical settings, so the comparison is paired and cannot be mislabelled by me again:
#   direct_out   the current behaviour: route on, direct term computed and discarded (dmix frozen, drift 0.0000)
#   direct_in    GLASSNET_ROUTE_DIRECT=1: the route base includes the direct term
#
# PREDICTION, WRITTEN BEFORE THE RUN:
#   P1  the direct_in arm's checkpoint shows dmix ablation damage > 1.0 point (it has been exactly 0.00 in every route-gate arm),
#       which proves the term now reaches the output and receives gradient;
#   P2  direct_in's held-out copy is within 2 points of direct_out's on the same seeds - including the term must not cost the copy
#       ability it is supposed to serve.
# FALSIFIER: if direct_in loses more than 3 points of held-out copy against direct_out, including the direct term inside the route
# damages the copy pathway and route/direct must stay mutually exclusive (then the 50M design uses direct WITHOUT route).
cd "$ROOT" || exit 1
unset PYTHONPATH PYTHONHOME
mkdir -p logs/routepair
while pgrep -f "train_chat.py" > /dev/null; do sleep 20; done
RUN="taskset -c 2 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/scripts/train_copy_task.py"
BASE="--steps 4000 --batch 128 --corpus-frac 0.5 --ckpt-from lens/runs/chat/matched_d512_s0_best.npz --eval-every 500 --device gpu --pointer --pointer-qk --route-gate --unset-pointer-only"
for S in 0 1; do
  $RUN $BASE --seed $S --out rp_out_s$S > logs/routepair/out_s$S.log 2>&1
  echo "direct_out s$S rc=$?"
  GLASSNET_ROUTE_DIRECT=1 $RUN $BASE --seed $S --out rp_in_s$S > logs/routepair/in_s$S.log 2>&1
  echo "direct_in s$S rc=$?"
done
echo "ROUTEPAIR COMPLETE"
