#!/bin/bash
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"   # resolved from this file, no machine path
# RL REWARD-DENSITY TEST (2026-11-13 11:55). This is the change docs/RL-V1-METHOD.md says has to happen.
#
# RECORDED PROBLEM: our RL lost to supervised twice, with a correct implementation. The stated reason is measurable - a supervised
# step labels EVERY answer token, while the RL reward is ONE bit per sampled sequence, so 400 RL steps buy less than 400 extra
# supervised steps (docs/RL-V1-METHOD.md). The doc's own first recommendation is reward density: dense credit assignment per token.
#
# THIS TEST: the addition task's answer is checkable digit by digit, so the reward no longer has to be one bit per sequence.
# glassnet/rl.py now has token_rewards(): +1 for a digit in the right place, -1 for a wrong one, -0.5 for a digit past the true
# length, and +1 on the final token for an exactly-right answer. tools/rl_compare.py --dense-reward builds a PER-TOKEN advantage
# against the same digit position of the other samples of the same prompt, instead of one sequence-level advantage per sample.
#
# Equal compute in every arm: 800 supervised-equivalent steps (supervised gets them all; the RL arms get 400 warm start + 400 RL).
#
# PREDICTIONS, WRITTEN BEFORE THE RUN:
#   P1  dense RL beats sparse RL on acc_in by >= 2 points at equal steps, on the same three seeds.
#   P2  dense RL closes at least HALF of the sparse-RL-to-supervised gap on acc_in.
#   P3  acc_gen stays near zero in every arm (the generalising split is known-hard here); if dense reward moves acc_gen, that is
#       the more interesting result and gets reported first.
# FALSIFIERS: if dense and sparse land within 1 point of each other, reward density was NOT the binding constraint, and the next
# change is the reward specification itself rather than its resolution.
cd "$ROOT" || exit 1
unset PYTHONPATH PYTHONHOME
mkdir -p logs/rl_dense runs/rl

# ARM 1 - supervised, 800 steps (all of the compute as supervision)
for S in 0 1 2; do
  nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/rl_compare.py --arm supervised --steps 800 --lr 0.02 \
      --seed $S > logs/rl_dense/sup_s$S.log 2>&1
  echo "sup s$S rc=$?"
done

# ARM 2 - sparse RL (the recorded method): 400 supervised warm start + 400 RL steps, one bit per sequence
for S in 0 1 2; do
  nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/rl_compare.py --arm rl --sft_steps 400 --steps 400 --lr 0.02 \
      --entropy_beta 0.5 --seed $S > logs/rl_dense/sparse_s$S.log 2>&1
  echo "sparse s$S rc=$?"
done

# ARM 3 - dense RL: identical except the reward is per digit
for S in 0 1 2; do
  nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/rl_compare.py --arm rl --sft_steps 400 --steps 400 --lr 0.02 \
      --entropy_beta 0.5 --dense-reward --seed $S > logs/rl_dense/dense_s$S.log 2>&1
  echo "dense s$S rc=$?"
done
echo "RL-DENSE ARMS COMPLETE"
