#!/usr/bin/env bash
# CON200 C3b / FREEZE-ONLY ARM - written 2026-12-10.
# Question this arm answers: of C3's -5.70 (30.36 vs S0's own 36.06 at ep16), how much is the mask
# STOPPING and how much is the COVERAGE FORCING? C3 changed both at once (--density-partition = frozen
# mask AND reach 6256/6256). This arm changes only the freezing: per-row top-200 picked once from the
# ep13 weights, mask held fixed, no coverage forcing. Wire count is the same by construction (42 x 200).
# Control is free and exact: S0's own ep14/15/16 (35.76 / 36.13 / 36.06) from the same weights and RNG.
# Prediction on record before launch: lens/runs/CON200-FREEZEONLY-PREDICTION.txt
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
LOG="$ROOT/lens/runs/chat/FREEZE-ONLY-EP13-LOG.txt"
RESUME_CK="$ROOT/lens/runs/chat/denscon200_s0_ep13.npz"
RESUME_EP=13
[ -f "$RESUME_CK" ] || { echo "REFUSING: resume checkpoint missing: $RESUME_CK" >&2; exit 4; }
{
  echo "=== FREEZE-ONLY-EP13 launch $(date -Is) ==="
  echo "resume source: denscon200_s0_ep13.npz (epoch 13), rng sidecar denscon200_s0_ep13_rng.json"
  echo "control (S0 own, denscon200_s0_history.jsonl): ep13 35.24 | ep14 35.76 ep15 36.13 ep16 36.06"
  echo "C3 freeze+coverage (FREEZE-EP13-LOG.txt): ep14 29.29 ep15 30.31 ep16 30.36"
  echo "prediction: freeze-only ep16 33.00-35.50, reach must print 74-75 % (bars: CON200-FREEZEONLY-PREDICTION.txt)"
} >> "$LOG"
nice -n 19 ionice -c 3 "$PY" lens/runs/_tmp/train_chat_prefix3_density.py \
  --d 256 --window 64 --epochs 16 --batch 32 --assistant-only --opt relgrad --opt-lr 0.4 --seed 0 \
  --max-windows 400000 --lam-concept 0.6 --density-topk-concepts 200 --freeze-mask \
  --resume "$RESUME_CK" --resume-ep "$RESUME_EP" \
  --out denscon200_s0frozenonly13 >> "$LOG" 2>&1
rc=$?
echo "--- FREEZE-ONLY-EP13 train exit=$rc $(date -Is)" >> "$LOG"
exit "$rc"
