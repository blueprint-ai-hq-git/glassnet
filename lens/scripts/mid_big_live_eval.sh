#!/bin/bash
# mid_big_live_eval.sh - mid-arm read of the BIG-pool arm on the CURRENT latest.pt (not best.pt),
# read-only w.r.t. training. Same two pre-registered gate measures as mid_big_eval.sh:
#   probe_chat.py <snap> 100M 48  -> lens/runs/mid_big_live_probe.txt
#   eval_speech.py <snap>         -> lens/runs/mid_big_live_gate.txt
set -uo pipefail
export PATH="/usr/local/bin:/usr/bin:/bin:$HOME/.local/bin"
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
PY=/home/yahya/hermes-env/bin/python
export OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
SRC=lens/runs/roll-BIG-100M/latest.pt
SNAP=lens/runs/snap-BIG-live.pt
echo "=== mid BIG live eval $(date) src=$SRC size=$(stat -c%s "$SRC") ==="
cp -f "$SRC" "$SNAP" || exit 1
echo "snapshot bytes: $(stat -c%s "$SNAP")"
nice -n 19 ionice -c 3 $PY -u probe_chat.py "$SNAP" 100M 48 > lens/runs/mid_big_live_probe.txt 2>&1
echo "probe rc=$?"
nice -n 19 ionice -c 3 $PY -u eval_speech.py "$SNAP" > lens/runs/mid_big_live_gate.txt 2>&1
echo "gate rc=$?"
tail -1 lens/runs/mid_big_live_probe.txt
tail -1 lens/runs/mid_big_live_gate.txt
echo "=== MID_BIG_LIVE_EVAL DONE $(date) ==="
