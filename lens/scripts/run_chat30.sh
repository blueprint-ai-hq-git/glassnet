#!/usr/bin/env bash
# 30-EPOCH MATCHED COMPARISON (2026-12-04). Our readable arm and the plain control are both still
# moving at epoch 10, so the 10-epoch verdict (+0.68 for plain, +2.17 at epoch 9) is a snapshot of a
# curve, not a settled comparison. This runs BOTH to 30 epochs, three seeds, identical data and mask.
set -uo pipefail
ROOT="${GLASSNET_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "$ROOT" || exit 2
unset PYTHONPATH PYTHONHOME
export PYTHONPATH="$ROOT:$ROOT/lens/scripts:$ROOT/lens/runs/_tmp"
PY="$ROOT/.venv-gpu/bin/python3"; [ -x "$PY" ] || PY=python3
"$PY" -c "import numpy" 2>/dev/null || { echo "REFUSING: no numpy" >&2; exit 3; }
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export CHAT_DATA_DIR="$ROOT/data/chat/prepared_bpe"
LOG="$ROOT/lens/runs/chat/CHAT30-LOG.txt"; DONE="$ROOT/lens/runs/chat/CHAT30-DONE"; rm -f "$DONE"
echo "=== 30-epoch matched comparison start $(date '+%F %T') ===" >> "$LOG"
for S in 0 1 2; do
  echo "--- PLAIN seed=$S start $(date '+%F %T')" >> "$LOG"
  nice -n 19 ionice -c 3 "$PY" lens/scripts/train_chat_plain.py --d 32 --hidden 240 --window 64 \
      --epochs 30 --batch 32 --lr 0.3 --lr-decay 0.85 --seed "$S" --max-windows 400000 \
      --val-windows 20000 --out "plainchat30_s${S}" >> "$LOG" 2>&1
  echo "--- PLAIN seed=$S exit=$? end $(date '+%F %T')" >> "$LOG"
done
for S in 0 1 2; do
  echo "--- OURS seed=$S start $(date '+%F %T')" >> "$LOG"
  nice -n 19 ionice -c 3 "$PY" lens/runs/_tmp/train_chat_prefix3.py --d 256 --window 64 --epochs 30 \
      --batch 32 --assistant-only --opt relgrad --opt-lr 0.4 --seed "$S" --max-windows 400000 \
      --out "ours30_s${S}" >> "$LOG" 2>&1
  echo "--- OURS seed=$S exit=$? end $(date '+%F %T')" >> "$LOG"
done
echo "=== 30-epoch matched comparison COMPLETE $(date '+%F %T') ===" >> "$LOG"
touch "$DONE"
