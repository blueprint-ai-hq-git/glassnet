#!/bin/bash
# Dose response for the repetition charge. lam_rep 1.0 worked (echo 0.6%) and destroyed accuracy (6.25%), because the
# repetition term was ~3x the correctness term. Predictions before the run: docs/history/RL-LADDER-1.md (P4, P5).
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
export OPENBLAS_NUM_THREADS=2
PY="nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/scripts/train_rl.py"
echo "=== $(date '+%F %T') ARM d01 (lam_rep 0.1) ==="
$PY --mode rl --lam-rep 0.1 --steps 2000 --batch 256 --lr 0.05 --out rl_d01 --device gpu || exit 1
echo "=== $(date '+%F %T') ARM d03 (lam_rep 0.3) ==="
$PY --mode rl --lam-rep 0.3 --steps 2000 --batch 256 --lr 0.05 --out rl_d03 --device gpu || exit 1
echo "=== $(date '+%F %T') RL DOSE DONE ==="
