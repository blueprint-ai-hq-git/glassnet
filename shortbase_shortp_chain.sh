#!/bin/bash
# shortbase_shortp_chain.sh - 2026-12-26: base-pool fix v4. Same v1 pool, but POOL_SHORT_P=0.9 so a
# chat step draws a short-direct row 90% of the time, 12,000 steps.
# Why: docs/history/SHORT-STOP-LADDER.md "Base-pool fix v4". eval_short_train.py showed the earlier
# arms stop on only 6-11 of 30 of their OWN short training rows; train_pool.py samples one row per
# step uniformly, so 3000 steps visited each of the 1,555 short rows ~0.14 times.
# PRE-REGISTERED GATE (written in the doc before the run):
#   stop_by_eos >= 4/5 AND loops <= 1/5 AND held-out chat CE <= 2.3775.
set -uo pipefail
export PATH="/usr/local/bin:/usr/bin:/bin:$HOME/.local/bin"
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
PY=/home/yahya/hermes-env/bin/python
export OMP_NUM_THREADS=6 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export POOL_PATH=data/pool10M_shortbase/pool.jsonl
export POOL_VAL_FROM=data/pool10M/pool.jsonl
export POOL_EOS_W=1.0
export POOL_SHORT_P=0.9

echo "=== shortbase shortp arm: v1 pool, POOL_SHORT_P 0.9, 12000 steps, lr 1e-5 ==="
POOL_SEED=1 POOL_SIZE=100M POOL_STEPS=12000 POOL_LR=1e-5 \
POOL_SRC=lens/runs/roll-CLEAN-CHAT-100M/best.pt \
POOL_OUT=lens/runs/roll-SHORTBASE-SHORTP-100M \
  nice -n 19 ionice -c 3 $PY -u train_pool.py > lens/runs/shortbase_shortp_sft.log 2>&1
echo "shortbase shortp sft rc=$?"
nice -n 19 ionice -c 3 $PY -u eval_speech.py lens/runs/roll-SHORTBASE-SHORTP-100M/best.pt > lens/runs/shortbase_shortp_gate.txt 2>&1
echo "shortbase shortp gate rc=$?"
nice -n 19 ionice -c 3 $PY -u eval_short_train.py lens/runs/roll-SHORTBASE-SHORTP-100M/best.pt 30 > lens/runs/shortbase_shortp_selfcheck.txt 2>&1
echo "shortbase shortp selfcheck rc=$?"
tail -1 lens/runs/shortbase_shortp_gate.txt
tail -1 lens/runs/shortbase_shortp_selfcheck.txt
