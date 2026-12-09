#!/usr/bin/env bash
# VERIFY --density-partition, NOT a research arm (2026-12-09).
# WHY: denscon200_s0 uses the independent per-row top-k at train_chat_prefix3_density.py:990 and reaches only
# 74.23 % of words (ep5 census), which its own pre-registration calls VOID. lens/sparse_assign.py builds a
# partitioned mask with 100 % reach at the same 8,400 wires; this script proves the TRAINER path (not just the
# module) builds that mask, holds it fixed, and keeps reach at 100 % after the gradient has been applied.
# 1 epoch, 400 windows, d=32: this is a wiring check, its accuracy number means nothing and is not published.
set -u
ROOT="/run/media/yahya/HARD DISK 4/GlassNet"
cd "$ROOT" || exit 2
unset PYTHONPATH PYTHONHOME TC_CONCEPTS
export PYTHONPATH="$ROOT:$ROOT/lens/scripts:$ROOT/lens/runs/_tmp"
export TC_CONCEPTS=chat_concepts_wide_all
PY="$ROOT/.venv-gpu/bin/python3"; [ -x "$PY" ] || PY=python3
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export CHAT_DATA_DIR="$ROOT/data/chat/prepared_bpe"
LOG="$ROOT/lens/runs/chat/PARTITION-WIRING-TEST-LOG.txt"
{
  echo "=== --density-partition wiring test, start $(date '+%F %T') ==="
} >> "$LOG"
nice -n 19 ionice -c 3 "$PY" lens/runs/_tmp/train_chat_prefix3_density.py --d 32 --window 64 --epochs 1 \
    --batch 32 --assistant-only --opt relgrad --opt-lr 0.4 --seed 0 --max-windows 400 \
    --lam-concept 0.6 --density-topk-concepts 210 --density-partition --out partverify_s0 >> "$LOG" 2>&1
echo "--- exit=$? $(date '+%F %T')" >> "$LOG"
