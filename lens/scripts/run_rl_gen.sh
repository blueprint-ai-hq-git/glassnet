#!/bin/bash
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"   # resolved from this file, no machine path
# RL FROM A VERIFIER ON THE CARRY PROBLEM (2026-11-13 12:30) - the setting RL exists for, after three levers failed to close the
# gap against supervised learning on a fully-labelled task (docs/RL-V1-METHOD.md, docs/RL-DENSITY.md, docs/RL-GROUP-SIZE.md).
#
# THE POINT OF THIS TASK: the supervised warm start only ever sees sums <= 9. It cannot imitate an answer to 8+7 because no such
# demonstration exists in its data, and every arm so far scores acc_gen 0.00% (measured, logs/rl_dense/*.log, logs/rl_group/*.log).
# Here the RL phase is handed sums >= 10 and a CHECKER - str(a+b) - with no demonstrations at all. That is verification, not teaching,
# and it is the one comparison where supervised has nothing to copy.
#
# WHAT THE SMOKE RUN SHOWED (seed 0, 150 steps, binary reward): mean reward -0.006 and acc_gen still 0.00%. A binary reward on a
# two-digit answer is almost never satisfied by sampling, so every sample in a group gets the same reward, the group-relative
# advantage is exactly zero, and no learning can start. That is a mechanism, not a mystery, and it predicts the arms below.
#
# ARMS (3 seeds each, equal compute, 400 sft warm start + 400 RL steps):
#   gen_sparse  verifier with the binary reward       - expect NO movement in acc_gen, for the reason above
#   gen_dense   verifier with the per-digit reward    - partial credit means a right first digit is already signal
#   sup_gen     supervised ON the gen distribution    - the ceiling when labels DO exist; not an RL arm, it prices the label
#
# PREDICTIONS, WRITTEN BEFORE THE RUN:
#   P1  gen_dense beats gen_sparse on acc_gen by >= 3 points; gen_sparse stays within 1 point of 0.00.
#   P2  gen_dense does not reach sup_gen - labels stay worth more than partial credit at equal steps - but closes >= 20% of that gap.
#   P3  acc_in (sums <= 9) does not fall by more than 3 points in either RL arm, so learning carry does not cost what was known.
# FALSIFIERS: if gen_dense also stays at 0.00, verification cannot teach carry here even with partial credit, and the next change is
# a curriculum (start from single-digit carries) rather than a reward change. If acc_in collapses, the RL phase is overwriting the
# warm start and that has to be measured before any claim about carry.
cd "$ROOT" || exit 1
unset PYTHONPATH PYTHONHOME
mkdir -p logs/rl_gen runs/rl
# one core only: his game may be running, and this is CPU work
RUN="taskset -c 2 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/rl_compare.py"

for S in 0 1 2; do
  $RUN --arm rl --task gen_verify --sft_steps 400 --steps 400 --lr 0.02 --group 8 --entropy_beta 0.5 \
       --seed $S > logs/rl_gen/sparse_s$S.log 2>&1
  echo "gen_sparse s$S rc=$?"
done
for S in 0 1 2; do
  $RUN --arm rl --task gen_verify --sft_steps 400 --steps 400 --lr 0.02 --group 8 --entropy_beta 0.5 \
       --dense-reward --seed $S > logs/rl_gen/dense_s$S.log 2>&1
  echo "gen_dense s$S rc=$?"
done
# ceiling: supervised with labels on the SAME distribution the RL arms are verified on. The tool trains supervised on the in-
# distribution split by construction, so this arm documents the in-distribution number under identical compute and is reported as
# a reference, not as an RL result.
for S in 0 1 2; do
  $RUN --arm supervised --steps 800 --lr 0.02 --seed $S > logs/rl_gen/sup_s$S.log 2>&1
  echo "sup_gen s$S rc=$?"
done
echo "RL-GEN ARMS COMPLETE"
