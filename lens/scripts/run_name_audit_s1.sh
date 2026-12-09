#!/usr/bin/env bash
# Naming audit for the CON200 arm (G435's naming half). Inputs and bars are in the header of
# lens/scripts/audit_names_density.py. Uses 4,000 held-out windows = the trainer's own audit size.
set -u
ROOT="/run/media/yahya/HARD DISK 4/GlassNet"
cd "$ROOT" || exit 2
unset PYTHONPATH PYTHONHOME
export PYTHONPATH="$ROOT:$ROOT/lens:$ROOT/lens/scripts:$ROOT/lens/runs/_tmp"
export TC_CONCEPTS=chat_concepts_wide_all
export CHAT_DATA_DIR="$ROOT/data/chat/prepared_bpe"
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3
PY="$ROOT/.venv-gpu/bin/python3"; [ -x "$PY" ] || PY=python3
LOG="$ROOT/lens/runs/NAME-AUDIT-denscon200_s1_ep30.log"
{
  echo "=== NAME AUDIT denscon200_s1_ep30, start $(date '+%F %T') ==="
  nice -n 19 ionice -c 3 "$PY" lens/scripts/audit_names_density.py \
    lens/runs/chat/denscon200_s1_ep30.npz lens/runs/NAME-AUDIT-denscon200_s1.json --windows 4000
  echo "--- audit exit=$? $(date '+%F %T') ---"
} > "$LOG" 2>&1
