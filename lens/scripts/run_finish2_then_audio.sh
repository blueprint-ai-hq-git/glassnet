#!/usr/bin/env bash
# FINISH SEED 2, THEN RUN THE AUDIO LINE (2026-12-05, after the reboot that fixed the driver).
#
# State this picks up: seed 2 was stopped at epoch 25 of 30 by the shutdown (best 57.20% at epoch 24,
# 25 checkpoints on disk). The audio re-run was queued but never started, because it was waiting for a
# text job that the shutdown killed. Both are now done in one sequential unit - never two trainers at
# once on this machine.
set -uo pipefail
ROOT="${GLASSNET_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "$ROOT" || exit 2
unset PYTHONPATH PYTHONHOME
export PYTHONPATH="$ROOT:$ROOT/lens/scripts:$ROOT/lens/runs/_tmp"
PY="$ROOT/.venv-gpu/bin/python3"; [ -x "$PY" ] || PY=python3
"$PY" -c "import numpy" 2>/dev/null || { echo "REFUSING: no numpy in $PY" >&2; exit 3; }
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export CHAT_DATA_DIR="$ROOT/data/chat/prepared_bpe"
LOG="$ROOT/lens/runs/chat/FINISH2-LOG.txt"
DONE="$ROOT/lens/runs/chat/FINISH2-DONE"
rm -f "$DONE"
echo "=== finish seed 2 + audio line, start $(date '+%F %T') ===" >> "$LOG"

RES="$ROOT/lens/runs/chat/ours30res_s2_ep25.npz"
if [ -f "$RES" ]; then
    echo "--- resume seed 2 from $(basename "$RES") ($(stat -c%s "$RES") bytes) -> new out ours30fin_s2" >> "$LOG"
    nice -n 19 ionice -c 3 "$PY" lens/runs/_tmp/train_chat_prefix3.py --d 256 --window 64 --epochs 30 \
        --batch 32 --assistant-only --opt relgrad --opt-lr 0.4 --seed 2 --max-windows 400000 \
        --resume "$RES" --resume-ep 25 --out "ours30fin_s2" >> "$LOG" 2>&1
    echo "--- seed 2 exit=$? $(date '+%F %T')" >> "$LOG"
else
    echo "--- REFUSING: seed 2 checkpoint missing at $RES; skipping the text half" >> "$LOG"
fi

# audio: current two-concept data, checkpoint every epoch, then verify the final one with a second pass
echo "--- audio train start $(date '+%F %T')" >> "$LOG"
nice -n 19 ionice -c 3 "$PY" lens/scripts/train_audio.py >> "$LOG" 2>&1
echo "--- audio train exit=$? $(date '+%F %T')" >> "$LOG"

LAST=$("$PY" - <<'EOF'
import glob, os, re
eps = {}
for f in glob.glob("lens/runs/audio/audio_v1_full_ep*.npz"):
    m = re.search(r"_ep(\d+)", os.path.basename(f))
    if m: eps[int(m.group(1))] = f
print(eps[max(eps)] if eps else "")
EOF
)
echo "--- newest full checkpoint: ${LAST:-NONE}" >> "$LOG"
if [ -n "$LAST" ]; then
    "$PY" lens/scripts/verify_audio.py --ckpt "$LAST" >> "$LOG" 2>&1
    echo "--- verify exit=$? $(date '+%F %T')" >> "$LOG"
fi

echo "=== COMPLETE $(date '+%F %T') ===" >> "$LOG"
touch "$DONE"
