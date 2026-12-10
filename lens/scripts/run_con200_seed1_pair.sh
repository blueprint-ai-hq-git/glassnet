#!/usr/bin/env bash
# CON200 seed-1 replicates for the coverage question - written 2026-12-10 12:5x, AFTER the seed-0 S1b result.
# WHY: seed 0 gave a 4.23-point contrast at ep16 - S1b (from scratch, frozen mask, NO coverage) 22.73 vs
# S1 (from scratch, partition = coverage) 26.96. That flips the 08:45 reading ("coverage forcing costs you")
# into "coverage forcing helps when it is on from step 0". One seed cannot carry that, and the sibling-arm
# spread on S0 was only ~0.4 (35.76/36.13/36.06), so the effect is large but unconfirmed.
# This script runs BOTH arms at seed 1, back to back, in the same batching so host load is matched.
# Rotation: S1b-seed1 (no coverage) first, because it is the number that decides the reading.
# Pre-registration in lens/runs/CON200-S1B-PREDICTION.txt (seed-1 addendum): the contrast stands only if the
# sign is the same and |delta| >= 2.00 at ep16 on seed 1; otherwise the sentence is withdrawn, not softened.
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
COMMON="--d 256 --window 64 --epochs 30 --batch 32 --assistant-only --opt relgrad --opt-lr 0.4 --max-windows 400000 --lam-concept 0.6 --density-topk-concepts 200"

LOGA="$ROOT/lens/runs/chat/DENSITY-CONCEPTS200-S1B-SEED1-LOG.txt"
{
  echo "=== S1b seed 1 (from scratch, --freeze-mask, NO coverage) start $(date -Is) ==="
  echo "=== seed-0 pair: S1b 22.73 vs S1 26.96 at ep16 -> this replicate decides whether that holds ==="
} >> "$LOGA"
nice -n 19 ionice -c 3 "$PY" lens/runs/_tmp/train_chat_prefix3_density.py $COMMON \
    --seed 1 --freeze-mask --out denscon200_s1b_seed1 >> "$LOGA" 2>&1
echo "--- S1b seed1 train exit=$? $(date -Is)" >> "$LOGA"

LOGB="$ROOT/lens/runs/chat/DENSITY-CONCEPTS200-S1-SEED1-LOG.txt"
{
  echo "=== S1 seed 1 (from scratch, --density-partition = coverage) start $(date -Is) ==="
  echo "=== matched partner of S1b seed 1; seed-0 S1 = denscon200_s1_history.jsonl ==="
} >> "$LOGB"
nice -n 19 ionice -c 3 "$PY" lens/runs/_tmp/train_chat_prefix3_density.py $COMMON \
    --seed 1 --density-partition --out denscon200_s1_seed1 >> "$LOGB" 2>&1
echo "--- S1 seed1 train exit=$? $(date -Is)" >> "$LOGB"
echo "=== replicate pair DONE $(date -Is) ===" >> "$LOGB"
