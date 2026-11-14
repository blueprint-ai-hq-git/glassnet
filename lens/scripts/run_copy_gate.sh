#!/bin/bash
# The gated pointer arm: everything from the Q/K run plus a learned per-token gate on the pointer output.
# Evidence for it: pointer-only accuracy on the same checkpoint was 84.0% taught / 66.3% held-out, while the assembled
# model scored 94.2% / 0.5%. The mechanism works and is outvoted (docs/history/POINTER-WORKS-DROWNED-OUT.md).
# PREDICTION, before the run: full-model held-out copying reaches at least 50%.
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
export OPENBLAS_NUM_THREADS=2
LOG=lens/runs/COPY-GATE.txt
{
echo "=== $(date '+%F %T') gated pointer arm: 200k windows, 6000 steps, lr 0.3, GPU ==="
nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/scripts/train_copy_task.py \
  --pointer --pointer-qk --pointer-gate --train-items 200000 --steps 6000 --batch 256 --lr 0.3 \
  --eval-every 1000 --out copy_gate_s0 --device gpu
echo "=== $(date '+%F %T') COPY GATE DONE rc=$? ==="
} >> $LOG 2>&1
