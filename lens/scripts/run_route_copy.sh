#!/bin/bash
# THE ROUTE/DIRECT TEST, IN THE ONLY TRAINER THAT HAS ROUTE (2026-11-13 16:20)
#
# WHAT I GOT WRONG: the previous arm (run_route_arm.sh) passed --direct but no route flag, and `train_chat.py` HAS NO ROUTE FLAG at
# all (checked: its argparse has --pointer, --pointer-qk, --direct, --direct-mode, --direct-rank and no --route*). So that arm trained
# with route OFF, which is exactly the reference recipe - it is a REPLICATION, not the test I claimed. Its checkpoint reports
# route=False, which is how the mistake was caught.
#
# What the replication is worth: it re-ran the reference recipe with the same seed and produced 19.88% by position at epoch 1 against
# matched_d512_s0's 19.69% - a second reference-side data point for the dmix comparison.
#
# WHERE THE BUG ACTUALLY BITES: `route` exists only in lens/scripts/train_copy_task.py (--route-gate), which is why every copy
# checkpoint has route=True and a frozen (drift 0.0000) dmix. So the fix belongs there, and the valid test is a copy arm that trains
# from the pretrained base with route ON and the direct term INCLUDED (GLASSNET_ROUTE_DIRECT=1).
#
# PREDICTION, WRITTEN BEFORE THE RUN: with the term included, the copy arm's dmix receives gradient (ablation damage > 1.0 on the
# resulting checkpoint, against 0.00 for every route-gate arm so far) AND held-out copy is at least the route-gate reference's 33.0%
# (mean of three checkpoints, docs on the route-gate line). FALSIFIER: if held-out copy falls below 25%, including the direct term
# inside the route damages the copy pathway and route/direct must stay mutually exclusive.
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
mkdir -p logs/routecopy
while pgrep -f "train_chat.py" > /dev/null; do sleep 20; done
RUN="taskset -c 2 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/scripts/train_copy_task.py"
COMMON="--steps 4000 --batch 128 --corpus-frac 0.5 --ckpt-from lens/runs/chat/matched_d512_s0_best.npz --eval-every 500 --device gpu --route-gate"
for S in 0 1 2; do
  GLASSNET_ROUTE_DIRECT=1 $RUN $COMMON --seed $S --out routecopy_s$S > logs/routecopy/rc_s$S.log 2>&1
  echo "routecopy s$S rc=$?"
done
echo "ROUTECOPY COMPLETE"
