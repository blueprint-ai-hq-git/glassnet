#!/bin/bash
# shortbase_eosw4_chain.sh - 2026-12-26: third base-pool-fix arm. v1 pool (22.0% of chat track short),
# EOS loss weight 4 instead of 1. Same 3000 steps lr 1e-5 baseline as v1.
# Why: docs/history/SHORT-STOP-LADDER.md. v2 (48.8% short rows, EOSW=1) made stopping WORSE (stop 0/5,
# best CE 2.2839 at step 249). The untested lever on the base-pool fix is the EOS target weight.
# PRE-REGISTERED GATE (written in docs/history/SHORT-STOP-LADDER.md before the run):
#   stop_by_eos >= 4/5 AND loops <= 1/5 AND held-out chat CE <= 2.3775.
set -uo pipefail
export PATH="/usr/local/bin:/usr/bin:/bin:$HOME/.local/bin"
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
PY=/home/yahya/hermes-env/bin/python
export OMP_NUM_THREADS=6 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export POOL_PATH=data/pool10M_shortbase/pool.jsonl
export POOL_VAL_FROM=data/pool10M/pool.jsonl
export POOL_EOS_W=4.0

echo "=== shortbase eosw4 arm: v1 pool (22% short chat rows), EOSW 4, 3000 steps, lr 1e-5 ==="
POOL_SEED=1 POOL_SIZE=100M POOL_STEPS=3000 POOL_LR=1e-5 \
POOL_SRC=lens/runs/roll-CLEAN-CHAT-100M/best.pt \
POOL_OUT=lens/runs/roll-SHORTBASE-EOSW4-100M \
  nice -n 19 ionice -c 3 $PY -u train_pool.py > lens/runs/shortbase_eosw4_sft.log 2>&1
echo "shortbase eosw4 sft rc=$?"
nice -n 19 ionice -c 3 $PY -u eval_speech.py lens/runs/roll-SHORTBASE-EOSW4-100M/best.pt > lens/runs/shortbase_eosw4_gate.txt 2>&1
echo "shortbase eosw4 gate rc=$?"
tail -1 lens/runs/shortbase_eosw4_gate.txt
