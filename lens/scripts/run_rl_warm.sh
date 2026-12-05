#!/bin/bash
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"   # resolved from this file, no machine path
# RL ON A REACHABLE TASK (2026-11-13 13:00) - the standard setup this project has not once run in this configuration.
#
# MEASURED (docs/RL-REACHABILITY.md): the carry task is reachable - supervised on two-digit answers gets acc_gen 34.15 +/- 7.02.
# Every RL arm got 0.00 because none of them ever started from a model that could emit a two-digit answer, so the binary verifier was
# unsatisfiable and the advantage exactly zero.
#
# THE ARM: warm start on sums >= 10 (so the model CAN answer), then binary-verifier RL on the same distribution. The reward is now
# satisfiable, so the question changes from "can RL create a capability from nothing" (answered: no, three ways) to "does RL hold or
# improve a capability that already exists".
#
# PREDICTION, WRITTEN BEFORE THE RUN: acc_gen stays >= 25% (no destruction of a working capability) and improves by >= 3 points over
# the 34.15 warm-start reference in at least two of three seeds.
# FALSIFIER: acc_gen below 20% means RL destroys a working capability even when its reward is satisfiable - a harder and more useful
# negative than anything measured so far, because it would rule out the standard recipe on this task too.
cd "$ROOT" || exit 1
unset PYTHONPATH PYTHONHOME
mkdir -p logs/rl_warm runs/rl
RUN="taskset -c 2 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/rl_compare.py"
for S in 0 1 2; do
  $RUN --arm rl --task gen_verify --warm-dist gen --sft_steps 400 --steps 400 --lr 0.02 --group 8 --entropy_beta 0.5 \
       --diag --seed $S > logs/rl_warm/genwarm_s$S.log 2>&1
  echo "genwarm s$S rc=$?"
done
echo "RL-WARM COMPLETE"
