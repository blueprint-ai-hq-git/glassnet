#!/bin/bash
# The first RL ladder: control (ordinary training), then reward-only, then reward with a repetition charge.
# One change between arms so a difference can be attributed. Predictions: docs/history/RL-PREDICTIONS-2026-11-11.md
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
export OPENBLAS_NUM_THREADS=2
PY="nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/scripts/train_rl.py"
echo "=== $(date '+%F %T') ARM ce (control) ==="
$PY --mode ce  --steps 2000 --batch 256 --lr 0.05 --out rl_ce --device gpu || exit 1
echo "=== $(date '+%F %T') ARM rl1 (reward = correct only) ==="
$PY --mode rl --lam-rep 0.0 --steps 2000 --batch 256 --lr 0.05 --out rl_1 --device gpu || exit 1
echo "=== $(date '+%F %T') ARM rl2 (reward = correct - repetition) ==="
$PY --mode rl --lam-rep 1.0 --steps 2000 --batch 256 --lr 0.05 --out rl_2 --device gpu || exit 1
echo "=== $(date '+%F %T') RL LADDER DONE ==="
