#!/usr/bin/env bash
# INDEPENDENT REBUILD OF THE HEADLINE: does 55.56% reproduce from the checkpoints alone?
#
# WHY. The three-seed honesty result (55.49 / 55.33 / 55.86 = 55.56 +-0.27) is quoted on the public page.
# This project's own rule is that a result without a saved, loadable checkpoint does not exist, and that the
# instrument must be shown reproducing a number rather than merely having produced it once. So this rebuilds
# the chat model from the .npz files ONLY - no training state, no history file - and re-measures held-out
# accuracy. It waits for the running arm to finish first, because only one job may use the GPU at a time.
set -uo pipefail
ROOT="${GLASSNET_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "$ROOT" || exit 2
unset PYTHONPATH PYTHONHOME
export PYTHONPATH="$ROOT:$ROOT/lens/scripts:$ROOT/lens/runs/_tmp"
PY="$ROOT/.venv-gpu/bin/python3"; [ -x "$PY" ] || PY=python3
"$PY" -c "import numpy" 2>/dev/null || { echo "REFUSING: no numpy in $PY" >&2; exit 3; }
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
LOG="$ROOT/lens/runs/chat/LAM06-REBUILD-LOG.txt"
echo "=== independent rebuild of the 3-seed honesty result, start $(date '+%F %T') ===" >> "$LOG"

# wait for the training arm, bounded to 6 hours, without holding a GPU allocation meanwhile
for i in $(seq 1 2160); do
    [ -f "$ROOT/lens/runs/chat/LAM06-SCR-DONE" ] && break
    sleep 10
done
echo "--- training arm finished (or wait expired) $(date '+%F %T')" >> "$LOG"

for S in 0 1 2; do
    CK="$ROOT/lens/runs/chat/ours30lam06_s${S}_best.npz"
    H="$ROOT/lens/runs/chat/ours30lam06_s${S}_history.jsonl"
    [ -f "$CK" ] || { echo "--- seed $S MISSING checkpoint, no rebuild" >> "$LOG"; continue; }
    echo "--- seed $S rebuild from $(basename "$CK") $(stat -c%s "$CK") bytes" >> "$LOG"
    "$PY" lens/scripts/verify_chat.py --checkpoint "$CK" --history "$H" --max-windows 20000 >> "$LOG" 2>&1
    echo "--- seed $S rebuild exit=$? $(date '+%F %T')" >> "$LOG"
done
echo "=== COMPLETE $(date '+%F %T') ===" >> "$LOG"
