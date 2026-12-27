#!/bin/bash
# mid_big_shortrows.sh - 2026-12-27: read the short-answer measure on the BIG-pool arm's CURRENT
# latest.pt. Read-only w.r.t. training (copies to a snapshot). Same measure and same 30 rows
# (data/pool10M_shortbase/pool.jsonl) as mid_v6_shortrows_ce.txt, so the numbers compare:
#   v5 baseline            answer CE 2.1527 | answer token acc 57.6%
#   v6 step 1749 (ovs)     answer CE 1.7921 | answer token acc 61.60% (154/250)
set -uo pipefail
export PATH="/usr/local/bin:/usr/bin:/bin:$HOME/.local/bin"
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
PY=/home/yahya/hermes-env/bin/python
export OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export POOL_PATH=data/pool10M_shortbase/pool.jsonl
export POOL_VAL_FROM=data/pool10M/pool.jsonl

SRC=lens/runs/roll-BIG-100M/latest.pt
SNAP=lens/runs/snap-BIG-sr.pt
echo "=== mid BIG shortrows $(date) src=$SRC size=$(stat -c %s "$SRC") ==="
cp -f "$SRC" "$SNAP" || exit 1
echo "snapshot bytes: $(stat -c %s "$SNAP")"
nice -n 19 ionice -c 3 $PY -u lens/scripts/measure_short_rows_ce.py "$SNAP" > lens/runs/mid_big_shortrows_ce.txt 2>&1
echo "shortrows rc=$?"
cat lens/runs/mid_big_shortrows_ce.txt
echo "=== MID_BIG_SHORTROWS DONE $(date) ==="
