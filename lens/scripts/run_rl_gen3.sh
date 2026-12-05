#!/bin/bash
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"   # resolved from this file, no machine path
# WHAT ACTUALLY COLLAPSES acc_in? (2026-11-13 12:45)
#
# MEASURED: gen_verify with per-digit reward takes acc_in from a ~22% warm start to 2.34 / 2.93 - and those two numbers are
# BIT-IDENTICAL across four different configurations: lr 0.02 (logs/rl_gen/dense_s0,s1), lr 0.005 (logs/rl_gen2/lr005_s0,s1) and
# a mixed in-distribution batch (logs/rl_gen2/mix_s0,s1, 609 pairs vs 400). When changing a variable produces the same output to
# two decimals, that variable is not the cause. Neither learning rate nor the data mix drives this.
#
# The remaining suspect is the ENTROPY FLOOR. On sums >= 10 the reward is ~0 for every sample (measured mean -0.006), so the
# group-relative advantage is exactly zero and the policy-gradient term contributes nothing. The entropy term is added
# UNCONDITIONALLY at beta 0.5, so it is then the only gradient touching the weights - it can walk the policy into a degenerate
# state all by itself, with no reward involved.
#
# ARM: identical to gen_dense except entropy_beta 0.
# PREDICTION, WRITTEN BEFORE THE RUN: with beta 0, acc_in stays within 3 points of the ~22% warm start (>= 19) because a zero-
# advantage phase should leave the weights alone. acc_gen is expected to stay 0.00.
# FALSIFIER: if acc_in still collapses to ~2-3 with beta 0, the entropy term is NOT the cause, and the damage comes from the
# per-digit reward path itself - which would mean my published attributions in docs/RL-GEN-VERIFY.md are wrong and must be corrected.
cd "$ROOT" || exit 1
unset PYTHONPATH PYTHONHOME
mkdir -p logs/rl_gen3 runs/rl
RUN="taskset -c 2 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/rl_compare.py"
for S in 0 1; do
  $RUN --arm rl --task gen_verify --sft_steps 400 --steps 400 --lr 0.02 --group 8 --entropy_beta 0.0 --dense-reward \
       --seed $S > logs/rl_gen3/noent_s$S.log 2>&1
  echo "noent s$S rc=$?"
done
echo "RL-GEN3 COMPLETE"
