#!/bin/bash
# mid_big_eval.sh - mid-arm read of the BIG-pool arm (roll-BIG-100M) WITHOUT touching the training files.
# Copies best.pt to a snapshot, then runs the SAME two measures the chain's pre-registered gate names:
#   probe_chat.py <snap> 100M 48   (16 questions, greedy)  -> lens/runs/mid_big_probe.txt
#   eval_speech.py <snap>          (5-probe speech gate)   -> lens/runs/mid_big_gate.txt
# Baseline for comparison (v5 arm roll-SHORTBASE-FIX-100M, from big_pool_chain.sh header):
#   stop 5/5, loops 0/5, 16-question probe exact answers 0/16, 14/16 stop.
set -uo pipefail
export PATH="/usr/local/bin:/usr/bin:/bin:$HOME/.local/bin"
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
PY=/home/yahya/hermes-env/bin/python
export OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
SRC=lens/runs/roll-BIG-100M/best.pt
SNAP=lens/runs/snap-BIG-mid.pt
echo "=== mid BIG eval $(date) src=$SRC size=$(stat -c%s "$SRC") ==="
cp -f "$SRC" "$SNAP" || exit 1
echo "snapshot bytes: $(stat -c%s "$SNAP")"
nice -n 19 ionice -c 3 $PY -u probe_chat.py "$SNAP" 100M 48 > lens/runs/mid_big_probe.txt 2>&1
echo "probe rc=$?"
nice -n 19 ionice -c 3 $PY -u eval_speech.py "$SNAP" > lens/runs/mid_big_gate.txt 2>&1
echo "gate rc=$?"
tail -1 lens/runs/mid_big_probe.txt
tail -1 lens/runs/mid_big_gate.txt
echo "=== MID_BIG_EVAL DONE $(date) ==="
