#!/usr/bin/env bash
# Naming audit for the S1b seed-1 arm (frozen mask, NO coverage) at whatever checkpoint is asked for.
# WHY: the S1b arm is mid-training (ep10/30 best held-out ASST 25.82 %, s1 ep30 shipped 29.90 %).
# The names question (parameter-free n_pf) has only ever been measured at ep30 of an arm, so this gives
# the FIRST mid-run read: does naming come up together with accuracy, or later/lagging?
# Same inputs, bars and held-out split as run_name_audit_s1.sh (4,000 held-out windows, split == 1).
# Usage: run_name_audit_s1b_seed1.sh <ckpt.npz> <tag>
set -u
ROOT="/run/media/yahya/HARD DISK 4/GlassNet"
cd "$ROOT" || exit 2
CKPT="${1:?usage: run_name_audit_s1b_seed1.sh <ckpt.npz> <tag>}"
TAG="${2:?usage: run_name_audit_s1b_seed1.sh <ckpt.npz> <tag>}"
[ -f "$CKPT" ] || { echo "REFUSING: no checkpoint $CKPT" >&2; exit 3; }
unset PYTHONPATH PYTHONHOME
export PYTHONPATH="$ROOT:$ROOT/lens:$ROOT/lens/scripts:$ROOT/lens/runs/_tmp"
export TC_CONCEPTS=chat_concepts_wide_all
export CHAT_DATA_DIR="$ROOT/data/chat/prepared_bpe"
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3
PY="$ROOT/.venv-gpu/bin/python3"; [ -x "$PY" ] || PY=python3
LOG="$ROOT/lens/runs/NAME-AUDIT-$TAG.log"
{
  echo "=== NAME AUDIT $TAG on $CKPT, start $(date '+%F %T') ==="
  echo "=== held-out ASST at this checkpoint is in the trainer log; this measures NAMES only ==="
  nice -n 19 ionice -c 3 "$PY" lens/scripts/audit_names_density.py \
    "$CKPT" "$ROOT/lens/runs/NAME-AUDIT-$TAG.json" --windows 4000
  echo "--- audit exit=$? $(date '+%F %T') ---"
} > "$LOG" 2>&1
tail -25 "$LOG"
