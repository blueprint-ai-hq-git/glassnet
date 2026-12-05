#!/usr/bin/env bash
# RESUME THE 30-EPOCH TEXT COMPARISON (2026-12-05).
#
# Why: seed 0 reached epoch 22 of 30 before the night teardown, and seeds 1 and 2 were never trained at
# 30 epochs at all (the old run's plain control has all three seeds at 30; our arm has only seed 0 partial).
# The matched comparison cannot be published until all three of our seeds have a 30-epoch number.
#
# The invocation for each run is copied verbatim from run_chat30.sh, with only two additions:
#   --resume and --resume-ep for seed 0, because its epoch-23 starting point is on disk.
# NOTHING IS OVERWRITTEN: each run writes to a NEW --out name, so the existing seed-0 checkpoints
# ours30_s0_ep*.npz stay exactly as they were (provenance rule: a re-run writes beside, never over).
set -uo pipefail
ROOT="${GLASSNET_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "$ROOT" || exit 2
unset PYTHONPATH PYTHONHOME
export PYTHONPATH="$ROOT:$ROOT/lens/scripts:$ROOT/lens/runs/_tmp"
PY="$ROOT/.venv-gpu/bin/python3"; [ -x "$PY" ] || PY=python3
"$PY" -c "import numpy" 2>/dev/null || { echo "REFUSING: no numpy in $PY" >&2; exit 3; }
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export CHAT_DATA_DIR="$ROOT/data/chat/prepared_bpe"
LOG="$ROOT/lens/runs/chat/TEXTRESUME-LOG.txt"
DONE="$ROOT/lens/runs/chat/TEXTRESUME-DONE"
rm -f "$DONE"
echo "=== text 30-epoch resume start $(date '+%F %T') ===" >> "$LOG"

# shape check: the resume checkpoint must exist and be the shape the model expects
RES="$ROOT/lens/runs/chat/ours30_s0_ep22.npz"
if [ ! -f "$RES" ]; then
    echo "REFUSING: resume checkpoint missing: $RES" >> "$LOG"; exit 4
fi
echo "--- resume checkpoint: $(basename "$RES") $(stat -c%s "$RES") bytes" >> "$LOG"

# 1) seed 0: continue from epoch 22 to 30
echo "--- OURS seed=0 resume from ep22 start $(date '+%F %T')" >> "$LOG"
nice -n 19 ionice -c 3 "$PY" lens/runs/_tmp/train_chat_prefix3.py --d 256 --window 64 --epochs 30 \
    --batch 32 --assistant-only --opt relgrad --opt-lr 0.4 --seed 0 --max-windows 400000 \
    --resume "$RES" --resume-ep 22 --out "ours30res_s0" >> "$LOG" 2>&1
echo "--- OURS seed=0 resume exit=$? end $(date '+%F %T')" >> "$LOG"

# 2) seeds 1 and 2: full 30 epochs, same flags, new output names
for S in 1 2; do
    echo "--- OURS seed=$S full 30ep start $(date '+%F %T')" >> "$LOG"
    nice -n 19 ionice -c 3 "$PY" lens/runs/_tmp/train_chat_prefix3.py --d 256 --window 64 --epochs 30 \
        --batch 32 --assistant-only --opt relgrad --opt-lr 0.4 --seed "$S" --max-windows 400000 \
        --out "ours30res_s${S}" >> "$LOG" 2>&1
    echo "--- OURS seed=$S exit=$? end $(date '+%F %T')" >> "$LOG"
done

echo "=== text 30-epoch resume COMPLETE $(date '+%F %T') ===" >> "$LOG"
touch "$DONE"
