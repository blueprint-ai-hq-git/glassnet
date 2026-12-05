#!/bin/bash
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"   # resolved from this file, no machine path
# KL-ANCHORED RL (2026-11-13 13:30) - the standard remedy for the failure just measured.
#
# MEASURED (docs/RL-DEGRADES.md): starting from a policy that can answer (warm start acc_gen 32.98 / 22.96 / 26.60), 400
# unanchored policy-gradient steps took acc_gen to 19.37 / 21.94 / 23.40 - worse in 3 of 3 seeds, -5.94 on average. Nothing was
# keeping the update near the policy that worked, and the entropy term was the only thing holding the distribution.
#
# THE ARM: identical, plus a KL penalty against a FROZEN copy of the warm-start policy
#     loss = policy_gradient + entropy_floor + beta * KL(policy || frozen_start)
# The KL term's gradient was checked numerically before use: max abs 6.096e-11, rel 1.557e-09, PASS (glassnet/rl.py: kl_to_fixed).
#
# PREDICTION, WRITTEN BEFORE THE RUN: at beta 5 and beta 20, acc_gen stays within 2 points of its own warm start in every seed
# (i.e. no degradation), and the higher beta holds closer than the lower one. If any arm improves acc_gen by >= 3 points, the
# anchored update is doing real work rather than just holding.
# FALSIFIER: if both betas still lose more than 5 points on average, an anchor does not save this update at this model size, and the
# RL line stops being tuned - it gets recorded as not competitive with supervised learning here (supervised reference 34.66 +/- 6.16).
cd "$ROOT" || exit 1
unset PYTHONPATH PYTHONHOME
mkdir -p logs/rl_kl runs/rl
RUN="taskset -c 2 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/rl_compare.py"
for B in 5.0 20.0; do
  for S in 0 1 2; do
    $RUN --arm rl --task gen_verify --warm-dist gen --sft_steps 400 --steps 400 --lr 0.02 --group 8 --entropy_beta 0.5 \
         --kl-beta $B --seed $S > logs/rl_kl/b${B}_s$S.log 2>&1
    echo "kl $B s$S rc=$?"
  done
done
echo "RL-KL COMPLETE"
