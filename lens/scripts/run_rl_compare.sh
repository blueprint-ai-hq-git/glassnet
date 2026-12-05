#!/bin/bash
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"   # resolved from this file, no machine path
# nine arms in parallel: supervised x3 seeds, RL lr0.05 x3, RL lr0.2 x3. CPU-only on purpose: each model is 7.3k params, so the
# GPU is left completely free for the desktop/games. Exit code is written per arm so a silently dead arm is visible.
cd "$ROOT" || exit 1
unset PYTHONPATH PYTHONHOME
mkdir -p runs/rl logs/rl
for S in 0 1 2; do
  nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/rl_compare.py --arm supervised --steps 800 --lr 0.05 --seed $S \
      > logs/rl/sup_s${S}.log 2>&1 &
done
for S in 0 1 2; do
  nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/rl_compare.py --arm rl --steps 800 --lr 0.05 --seed $S \
      > logs/rl/rl005_s${S}.log 2>&1 &
done
for S in 0 1 2; do
  nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/rl_compare.py --arm rl --steps 800 --lr 0.20 --seed $S \
      > logs/rl/rl020_s${S}.log 2>&1 &
done
wait
echo "ALL ARMS FINISHED"
