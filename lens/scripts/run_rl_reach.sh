#!/bin/bash
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"   # resolved from this file, no machine path
# REACHABILITY CHECK (2026-11-13 12:50) - is the carry task reachable AT ALL at 7,342 parameters?
#
# Every RL arm sits at acc_gen 0.00 (docs/RL-GEN-VERIFY.md, docs/RL-REWARD-HACK.md, docs/RL-SHAPE-HACK.md). Before spending another
# RL arm, the task itself has to be shown reachable when the model is actually GIVEN two-digit answers to learn from.
#
# PREDICTION: sup_both and sup_gen reach acc_gen >= 20% (the task is fair, RL can be measured honestly against it).
# FALSIFIER: acc_gen stays ~0.00 -> the task is beyond this model at this size and must be dropped rather than reward-tuned.
cd "$ROOT" || exit 1
unset PYTHONPATH PYTHONHOME
mkdir -p logs/rl_reach runs/rl
RUN="taskset -c 2 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/rl_compare.py"
for D in both gen; do
  for S in 0 1 2; do
    $RUN --arm supervised --sup-dist $D --steps 800 --lr 0.02 --seed $S > logs/rl_reach/sup_${D}_s$S.log 2>&1
    echo "sup_$D s$S rc=$?"
  done
done
echo "RL-REACH COMPLETE"
