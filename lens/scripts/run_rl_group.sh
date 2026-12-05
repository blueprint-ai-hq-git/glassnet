#!/bin/bash
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"   # resolved from this file, no machine path
# RL SAMPLE-COUNT TEST (queued 2026-11-13 12:15) - the last cheap lever the density result leaves open.
#
# STATE: sparse RL 18.84 +/- 1.00, dense RL 19.95 +/- 1.11, supervised 28.06 +/- 2.21 at equal compute (docs/RL-DENSITY.md).
# Dense reward bought +1.11 points (about 1.3 SE) against an 8.1-point deficit, so neither the implementation nor the reward
# resolution explains why RL loses.
#
# THIS TEST: the group-relative advantage uses only 8 samples per prompt, which makes its mean and std noisy - and a noisy
# baseline injects noise straight into every token weight. 32 samples per prompt gives a 4x less noisy baseline with the reward
# left exactly as it is. If that closes a large part of the gap, the problem was the ESTIMATOR; if it does not, the problem is the
# comparison itself (RL against fully-labelled supervision) and the line should move to a task with no demonstrations.
#
# PINNED TO ONE CORE (taskset -c 2): a game is running, so this must not take the machine even though it is only CPU
# work. One nice-19 core out of 12 threads, sequential seeds, is the lightest way to still get the number.
#
# PREDICTION, WRITTEN BEFORE THE RUN: dense RL at group 32 beats dense RL at group 8 (19.95 +/- 1.11) by >= 2 points on acc_in,
# on the same three seeds and identical settings otherwise. FALSIFIER: within 1 point of 19.95 means advantage variance is not the
# constraint either, and RL-vs-supervised on this task is closed as a task-design problem rather than a method problem.
# LAUNCH IT WITH launch_detached.sh, NOT with nohup. The first attempt at this arm died after printing its warm start with no
# traceback and 9 GB RAM free: it had been started with "nohup bash glassnet_chain.sh ... &" from a tool cell, which dies with that
# cell's process group. Use:  bash lens/scripts/launch_detached.sh rl_group lens/scripts/run_rl_group.sh rl_group
cd "$ROOT" || exit 1
unset PYTHONPATH PYTHONHOME
mkdir -p logs/rl_group runs/rl
for S in 0 1 2; do
  taskset -c 2 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/rl_compare.py --arm rl --sft_steps 400 --steps 400 --lr 0.02 \
      --entropy_beta 0.5 --dense-reward --group 32 --seed $S > logs/rl_group/g32_s$S.log 2>&1
  echo "g32 s$S rc=$?"
done
echo "RL-GROUP ARMS COMPLETE"
