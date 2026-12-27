#!/bin/bash
# mid_v6_eval.sh - 2026-12-27: early (mid-run) read of the v6 oversample gate on a snapshot of
# best.pt while arm v6 (train_pool.py, 12000 steps) is still training. Read-only w.r.t. the arm:
# copies best.pt to lens/runs/snap-SHORTBASE-OVS-mid.pt and runs the three gate measures on the copy.
# Gate being previewed (shortbase_oversample_chain.sh header): stop>=4/5, loops<=1/5,
# held-out chat CE <=3.3653, selfcheck exact >=6/30, answer CE <=1.50.
set -uo pipefail
export PATH="/usr/local/bin:/usr/bin:/bin:$HOME/.local/bin"
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
PY=/home/yahya/hermes-env/bin/python
export OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export POOL_PATH=data/pool10M_shortbase/pool.jsonl
export POOL_VAL_FROM=data/pool10M/pool.jsonl

SNAP=lens/runs/snap-SHORTBASE-OVS-mid.pt
SRC=lens/runs/roll-SHORTBASE-OVS-100M/best.pt
echo "=== mid v6 eval $(date) src=$SRC size=$(stat -c %s "$SRC") ==="
cp -f "$SRC" "$SNAP"
echo "snapshot bytes: $(stat -c %s "$SNAP")"
nice -n 19 ionice -c 3 $PY -u eval_speech.py "$SNAP"  > lens/runs/mid_v6_gate.txt 2>&1
echo "gate rc=$?"
nice -n 19 ionice -c 3 $PY -u eval_short_train.py "$SNAP" 30 > lens/runs/mid_v6_selfcheck.txt 2>&1
echo "selfcheck rc=$?"
nice -n 19 ionice -c 3 $PY -u lens/scripts/measure_short_rows_ce.py "$SNAP" > lens/runs/mid_v6_shortrows_ce.txt 2>&1
echo "shortrows rc=$?"
echo "--- gate tail ---"; tail -3 lens/runs/mid_v6_gate.txt
echo "--- selfcheck tail ---"; tail -3 lens/runs/mid_v6_selfcheck.txt
echo "--- shortrows ---"; cat lens/runs/mid_v6_shortrows_ce.txt
echo "=== MID_V6_EVAL DONE $(date) ==="
