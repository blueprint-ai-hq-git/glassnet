#!/bin/bash
# CARRY LINE, NOW WITH A CHECKPOINT (2026-11-25 16:50, written by the autonomous worker).
# WHY: every carry number from 11-21/11-23 exists only as text - lens/carryN.py had no weight saving, so the model that produced the
# number was gone. carryN.py now supports --out/--ckpt and the reload path was measured (20/20 identical decodes, max|dW| 0.000e+00,
# and --steps 0 on the saved file reproduces the held-out number exactly). This script spends the 4000 steps ONCE and keeps the model.
# PREDICTIONS (carryN.py's own, written 11-21 before the earlier runs; unchanged here):
#   P1 >= 80% exact on train | P2 >= 60% exact on held-out pairs | P3 with-carry within 15 points of no-carry
#   FALSIFIER: held-out <= 20% -> serialisation does not cover a real intermediate; the claim narrows to counting only.
# GATES: held-out pairs are rejected from training by construction (2000 pairs never trained on); the checkpoint is re-read and
#   compared inside the same run, so a result without a checkpoint cannot be reported by this path.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
OUT=lens/runs/CARRYN-FULL-r1.txt
CK=lens/runs/carryN_d3_s0.npz
{
  echo "=== carryN 3-digit carry chain, 4000 steps, checkpointed $(date '+%F %T') ==="
  nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/carryN.py --steps 4000 --digits 3 --seed 0 --n-eval 200 --out "$CK"
  echo "rc=$? ckpt=$CK"
} 2>&1 | tee "$OUT"
