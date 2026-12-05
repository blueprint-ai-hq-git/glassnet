#!/bin/bash
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"   # resolved from this file, no machine path
# CAN RL BOOTSTRAP A STRUCTURE THE MODEL HAS NEVER PRODUCED? (2026-11-13 13:25)
#
# MEASURED so far (docs/RL-REWARD-HACK.md): binary verification gives zero advantage; per-digit credit is collected by answering
# '1' to everything; a frequency correction cancels exactly inside a group-relative advantage. Underneath all three: every answer
# the model has ever been trained on is ONE token, so a two-digit answer needs a token pattern it has never emitted, and
# position-1 credit is unreachable.
#
# THE ARM: sparse verifier reward PLUS a 0.2 bonus for emitting any two-token answer. The bonus ignores correctness entirely and
# pays only for the SHAPE. Unlike the per-digit correction it is not constant within a group, so the advantage can act on it - this
# is the standard exploration fix for a structure the policy cannot reach.
#
# PREDICTION, WRITTEN BEFORE THE RUN: the share of sampled answers with two tokens rises above 20% (from ~0), and acc_gen moves
# off exactly 0.00 in at least one seed - i.e. RL bootstraps a novel structure and then finds some correctness.
# FALSIFIER: if two-token answers appear but acc_gen stays 0.00 in every seed, verification can bootstrap the SHAPE but not the
# ABILITY, and the honest conclusion is that carry needs demonstrations (a curriculum with two-digit answers), not a better reward.
# Control: acc_in must not collapse below 15% - the collapse in earlier arms is a known trap and this arm must not repeat it.
cd "$ROOT" || exit 1
unset PYTHONPATH PYTHONHOME
mkdir -p logs/rl_len runs/rl
RUN="taskset -c 2 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/rl_compare.py"
for S in 0 1 2; do
  $RUN --arm rl --task gen_verify --sft_steps 400 --steps 400 --lr 0.02 --group 8 --entropy_beta 0.5 \
       --len-bonus 0.2 --diag --seed $S > logs/rl_len/b02_s$S.log 2>&1
  echo "len-bonus s$S rc=$?"
done
echo "RL-LEN COMPLETE"
