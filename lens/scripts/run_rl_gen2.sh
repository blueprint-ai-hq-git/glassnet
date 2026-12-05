#!/bin/bash
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"   # resolved from this file, no machine path
# WHY DID PARTIAL CREDIT COLLAPSE IN-DISTRIBUTION ACCURACY? (2026-11-13 12:40)
#
# MEASURED (docs/RL-GEN-VERIFY.md): per-digit credit on sums >= 10 took acc_in from a ~22% warm start to 3.13%, while binary
# reward left it at 20.75%. Nine runs of every arm sat at acc_gen 0.00.
#
# Two candidate causes, separated here instead of guessed:
#   (a) LEARNING RATE - a 400-step RL phase at lr 0.02 overshooting a small model is the obvious way to lose 19 points;
#   (b) ONE-DISTRIBUTION TRAINING - the RL batch contained only sums >= 10, so nothing anchored the in-distribution behaviour.
#
# ARMS (2 seeds each, 400 sft warm start + 400 RL steps, one nice-19 core):
#   gen_dense_lr005  per-digit reward, lr 0.005        isolates (a)
#   gen_dense_mix    per-digit reward, lr 0.02, RL batch = in-distribution + >= 10   isolates (b)
#
# PREDICTION, WRITTEN BEFORE THE RUN: warm start is acc_in ~22 and collapse was 3.13. If (a) is the cause, gen_dense_lr005 keeps
# acc_in >= 15. If (b) is the cause, gen_dense_mix keeps acc_in >= 15. FALSIFIER: if BOTH stay <= 6, the damage is intrinsic to
# per-digit credit on this task and neither learning rate nor distribution mixing is the answer - partial credit is then dropped
# for this task rather than tuned further.
# acc_gen is reported too: it has been exactly 0.00 in all nine previous runs, so any move off zero is the more interesting result.
cd "$ROOT" || exit 1
unset PYTHONPATH PYTHONHOME
mkdir -p logs/rl_gen2 runs/rl
RUN="taskset -c 2 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/rl_compare.py"
for S in 0 1; do
  $RUN --arm rl --task gen_verify --sft_steps 400 --steps 400 --lr 0.005 --group 8 --entropy_beta 0.5 --dense-reward \
       --seed $S > logs/rl_gen2/lr005_s$S.log 2>&1
  echo "lr005 s$S rc=$?"
done
for S in 0 1; do
  $RUN --arm rl --task gen_verify --sft_steps 400 --steps 400 --lr 0.02 --group 8 --entropy_beta 0.5 --dense-reward \
       --mix-in-dist --seed $S > logs/rl_gen2/mix_s$S.log 2>&1
  echo "mix s$S rc=$?"
done
echo "RL-GEN2 COMPLETE"
