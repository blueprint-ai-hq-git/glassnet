#!/usr/bin/env bash
# OUR ARM AT 30 EPOCHS, WITH THE NORM ON (2026-12-04)
#
# Why: the plain control run at 30 epochs reaches ~68.7% assistant accuracy (seed 0 finished at 0.6869,
# seed 1 at 0.6782 by epoch 11) while our readable arm's published figure is 46.76% and it has never
# been trained past 10 epochs. That is not a comparison, it is two different budgets. This runs OUR arm
# for the same 30 epochs on the same data and the same mask, with the RMS-norm switch ON, because the
# missing normalisation was a real defect found today (no norm existed anywhere in the model).
#
# It waits for the control run to finish so the two never contend for the machine, and it refuses to
# start if the norm op does not pass its numerical check.
set -uo pipefail
ROOT="${GLASSNET_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "$ROOT" || exit 2
unset PYTHONPATH PYTHONHOME
export PYTHONPATH="$ROOT:$ROOT/lens/scripts:$ROOT/lens/runs/_tmp"
export PYTHONUNBUFFERED=1
PY="$ROOT/.venv-gpu/bin/python3"; [ -x "$PY" ] || PY=python3
"$PY" -c "import numpy" 2>/dev/null || { echo "REFUSING: no numpy" >&2; exit 3; }
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export CHAT_DATA_DIR="$ROOT/data/chat/prepared_bpe"

LOG="$ROOT/lens/runs/chat/NORM30-LOG.txt"
DONE="$ROOT/lens/runs/chat/NORM30-DONE"
CTRL_DONE="$ROOT/lens/runs/chat/CHAT30-DONE"
rm -f "$DONE"
echo "=== norm-on 30-epoch run start $(date '+%F %T') ===" >> "$LOG"

# the gate: no training with an unverified backward pass
if ! nice -n 19 "$PY" lens/scripts/gradcheck_rmsnorm.py >> "$LOG" 2>&1; then
    echo "=== REFUSED: rmsnorm gradcheck did not pass $(date '+%F %T') ===" >> "$LOG"
    exit 4
fi

# wait for the control run to finish, bounded so a dead control cannot block this forever
waited=0
while [ ! -f "$CTRL_DONE" ]; do
    sleep 60; waited=$((waited + 60))
    if [ $waited -ge 36000 ]; then
        echo "=== gave up waiting for the control after 10h $(date '+%F %T') ===" >> "$LOG"
        exit 5
    fi
done
echo "--- control finished, starting ours $(date '+%F %T')" >> "$LOG"

for S in 0 1 2; do
    echo "--- OURS+NORM seed=$S start $(date '+%F %T')" >> "$LOG"
    nice -n 19 ionice -c 3 "$PY" lens/runs/_tmp/train_chat_prefix3.py \
        --d 256 --window 64 --epochs 30 --batch 32 --assistant-only --opt relgrad --opt-lr 0.4 \
        --norm-input --seed "$S" --max-windows 400000 --out "ours30norm_s${S}" >> "$LOG" 2>&1
    rc=$?
    echo "--- OURS+NORM seed=$S exit=$rc end $(date '+%F %T')" >> "$LOG"
done

echo "=== norm-on 30-epoch run COMPLETE $(date '+%F %T') ===" >> "$LOG"
touch "$DONE"
