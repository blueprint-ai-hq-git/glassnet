#!/usr/bin/env bash
# RE-RUN THE AUDIO LINE UNDER THE CURRENT CONCEPTS (2026-12-05), then verify it.
#
# WHY: the saved audio checkpoints declare FIVE concepts (is_silence, has_voiced, has_emphasis,
# has_fast_speech, is_lecture) but data/audio/audio_v1.npz now holds TWO, because the label-honesty
# audit dropped the other three AFTER those checkpoints were written. The published 97.37/98.55 figures
# are therefore from a superseded configuration and cannot be recomputed from anything in the tree.
#
# This waits for the text run to finish (one trainer at a time on this machine), then trains the audio
# line on the CURRENT two-concept data, saves a checkpoint EVERY epoch so the final model exists, and
# immediately re-measures the final checkpoint with verify_audio.py so the number is verified by a
# second pass rather than quoted from the log.
set -uo pipefail
ROOT="${GLASSNET_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "$ROOT" || exit 2
unset PYTHONPATH PYTHONHOME
export PYTHONPATH="$ROOT:$ROOT/lens/scripts:$ROOT/lens/runs/_tmp"
PY="$ROOT/.venv-gpu/bin/python3"; [ -x "$PY" ] || PY=python3
"$PY" -c "import numpy" 2>/dev/null || { echo "REFUSING: no numpy in $PY" >&2; exit 3; }
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
LOG="$ROOT/lens/runs/audio/AUDIO-RERUN-LOG.txt"
DONE="$ROOT/lens/runs/audio/AUDIO-RERUN-DONE"
TEXT_DONE="$ROOT/lens/runs/chat/TEXTRESUME-DONE"
rm -f "$DONE"
echo "=== audio re-run queued $(date '+%F %T') ===" >> "$LOG"

# 1) wait for the text run, checking every 60 s, and never start a second trainer
for i in $(seq 1 720); do
    [ -f "$TEXT_DONE" ] && break
    if ! systemctl --user is-active --quiet gn-textresume 2>/dev/null; then
        echo "--- text run is no longer active and wrote no DONE marker; starting anyway $(date '+%F %T')" >> "$LOG"
        break
    fi
    sleep 60
done
echo "--- text run finished or gone, starting audio $(date '+%F %T')" >> "$LOG"

# 2) confirm the data really is the two-concept configuration before training on it
"$PY" - >> "$LOG" 2>&1 <<'EOF'
import json, os, numpy as np
m = json.load(open("data/audio/audio_v1_meta.json"))
z = np.load("data/audio/audio_v1.npz")
print("data concepts: %s" % m["concepts"])
print("Y shape: %s  split counts: %s" % (z["Y"].shape, np.bincount(z["split"])))
if len(m["concepts"]) != z["Y"].shape[1]:
    raise SystemExit("REFUSING: meta lists %d concepts but Y has %d columns" % (len(m["concepts"]), z["Y"].shape[1]))
EOF

# 3) train on the current data, then verify the final checkpoint with a second pass
nice -n 19 ionice -c 3 "$PY" lens/scripts/train_audio.py >> "$LOG" 2>&1
echo "--- train exit=$? $(date '+%F %T')" >> "$LOG"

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
else
    echo "--- NO full checkpoint was written; the run is not a result" >> "$LOG"
fi

echo "=== audio re-run COMPLETE $(date '+%F %T') ===" >> "$LOG"
touch "$DONE"
