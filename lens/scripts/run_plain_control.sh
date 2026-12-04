#!/usr/bin/env bash
# PLAIN-ARCHITECTURE CHAT CONTROL (2026-12-04)
#
# The gap this fills: both existing chat arms are the readable architecture and differ only in the
# optimiser, so the readable-vs-plain claim on TEXT has never been tested. This trains an ordinary
# network - token embedding, flatten the window, one ReLU hidden layer, next-token logits - on the
# same corpus, the same windows, the same assistant-only masked loss (lens/asst_mask.py, which
# reproduces the trainer's own count exactly) and the same epoch budget.
#
# Parameter count is matched to the readable model deliberately: 2,199,648 against 2,196,458, a
# difference of 0.15%. A comparison at a different size would not be a comparison.
#
# Three seeds, because one seed is not a result.
set -uo pipefail
ROOT="${GLASSNET_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "$ROOT" || exit 2
unset PYTHONPATH PYTHONHOME
export PYTHONPATH="$ROOT:$ROOT/lens/scripts:$ROOT/lens/runs/_tmp"
PY="$ROOT/.venv-gpu/bin/python3"; [ -x "$PY" ] || PY=python3
"$PY" -c "import numpy" 2>/dev/null || { echo "REFUSING: no numpy in $PY" >&2; exit 3; }
"$PY" -m py_compile lens/scripts/train_chat_plain.py || { echo "REFUSING: trainer does not compile" >&2; exit 4; }
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export CHAT_DATA_DIR="$ROOT/data/chat/prepared_bpe"

LOG="$ROOT/lens/runs/chat/PLAIN-CONTROL-LOG.txt"
DONE="$ROOT/lens/runs/chat/PLAIN-CONTROL-DONE"
rm -f "$DONE"
echo "=== plain-architecture chat control start $(date '+%F %T') ===" >> "$LOG"

for S in 0 1 2; do
    TAG="plainchat_d32_s${S}"
    echo "--- seed=$S start $(date '+%F %T') tag=$TAG" >> "$LOG"
    nice -n 19 ionice -c 3 "$PY" lens/scripts/train_chat_plain.py \
        --d 32 --hidden 240 --window 64 --epochs 10 --batch 32 --lr 0.3 --lr-decay 0.5 \
        --seed "$S" --max-windows 400000 --val-windows 20000 --out "$TAG" >> "$LOG" 2>&1
    rc=$?
    echo "--- seed=$S exit=$rc end $(date '+%F %T')" >> "$LOG"
    [ $rc -ne 0 ] && echo "--- seed=$S FAILED rc=$rc" >> "$LOG"
done

echo "=== plain-architecture chat control COMPLETE $(date '+%F %T') ===" >> "$LOG"
touch "$DONE"
