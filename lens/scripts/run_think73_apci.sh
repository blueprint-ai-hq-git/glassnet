#!/usr/bin/env bash
# C1 of PLANS.md round 73 (section 439): AP-CI on the two existing dumps. numpy only, no model, no GPU.
set -u
ROOT="/run/media/yahya/HARD DISK 4/GlassNet"
cd "$ROOT" || exit 2
unset PYTHONPATH PYTHONHOME
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
PY="$ROOT/.venv-gpu/bin/python3"; [ -x "$PY" ] || PY=python3
LOG="$ROOT/lens/runs/THINK73-APCI.log"
{
  echo "=== THINK73 AP-CI start $(date '+%F %T') ==="
  nice -n 19 ionice -c 3 "$PY" lens/scripts/think73_apci.py \
    --dump lens/runs/THINK70-MATCH.npz \
    --dump2 lens/runs/THINK70-SPARSE-ep30.npz \
    --blocks 63 --boot 2000 \
    --out lens/runs/THINK73-APCI.json
  echo "--- exit=$? $(date '+%F %T') ---"
} > "$LOG" 2>&1
