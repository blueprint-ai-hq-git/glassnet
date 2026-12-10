#!/usr/bin/env bash
# CON200 arm S1b - FREEZE-FROM-EP0, NO COVERAGE - written 2026-12-10.
# Purpose: split the 3.40 gap between S1 (partition from scratch, ep16 26.96) and C3 (partition from ep13,
# ep16 30.36) into "coverage was on for epochs 0-13" vs "the mask was picked on random-init weights".
# Recipe is S1's exactly (see lens/scripts/run_density_concepts200_s1_resume.sh for the parameter list);
# the ONE change is --freeze-mask instead of --density-partition, i.e. no coverage forcing.
# Pre-registration: lens/runs/CON200-S1B-PREDICTION.txt (written before launch).
set -u
ROOT="/run/media/yahya/HARD DISK 4/GlassNet"
cd "$ROOT" || exit 2
unset PYTHONPATH PYTHONHOME TC_CONCEPTS
export PYTHONPATH="$ROOT:$ROOT/lens/scripts:$ROOT/lens/runs/_tmp"
export TC_CONCEPTS=chat_concepts_wide_all
PY="$ROOT/.venv-gpu/bin/python3"; [ -x "$PY" ] || PY=python3
"$PY" -c "import numpy" 2>/dev/null || { echo "REFUSING: no numpy in $PY" >&2; exit 3; }
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3
export CHAT_DATA_DIR="$ROOT/data/chat/prepared_bpe"
LOG="$ROOT/lens/runs/chat/DENSITY-CONCEPTS200-S1B-LOG.txt"
{
  echo "=== CON200 S1b (FREEZE-FROM-EP0, NO COVERAGE) start $(date -Is) ==="
  echo "=== one change vs S1: --freeze-mask, not --density-partition; mask from random init, held fixed ==="
  echo "=== controls: S1 ep16 26.96 | C3 (freeze+coverage from ep13) ep16 30.36 | freeze-only from ep13 ep16 35.84 | S0 ep16 36.06 ==="
  echo "=== prediction: CON200-S1B-PREDICTION.txt (P1 30.00-33.00 coverage explains it, P2 26.00-29.50 it does not) ==="
} >> "$LOG"
nice -n 19 ionice -c 3 "$PY" lens/runs/_tmp/train_chat_prefix3_density.py \
    --d 256 --window 64 --epochs 30 --batch 32 --assistant-only --opt relgrad --opt-lr 0.4 --seed 0 \
    --max-windows 400000 --lam-concept 0.6 --density-topk-concepts 200 --freeze-mask \
    --out denscon200_s1b >> "$LOG" 2>&1
rc=$?
echo "--- S1b train exit=$rc $(date -Is)" >> "$LOG"
exit "$rc"
