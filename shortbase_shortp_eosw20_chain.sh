#!/bin/bash
# shortbase_shortp_eosw20_chain.sh - 2026-12-26: base-pool fix v5 (next rung after v4 SHORTP).
# PREPARED ONLY - do NOT launch unless roll-SHORTBASE-SHORTP-100M fails its pre-registered gate
# (stop_by_eos >= 4/5 AND loops <= 1/5 AND held-out chat CE <= 2.3775).
# Why: v4 fixed the visit count (POOL_SHORT_P=0.9, 93.7% of chat draws are short-direct) but left
# POOL_EOS_W=1, and the new sampler's eos signal is only 0.274% of the loss weight mass
# (lens/runs/eos_signal_shortp09_eosw1.txt). POOL_EOS_W=20 on the SAME sampler was measured at
# 5.203% (lens/runs/eos_signal_shortp09_eosw20.txt) - inside the 5-10% window the ladder asks for.
# Everything else identical to v4: same pool, same init (roll-CLEAN-CHAT-100M/best.pt),
# 12,000 steps, lr 1e-5, POOL_SEED=1, POOL_SHORT_P=0.9.
# PRE-REGISTERED GATE (same readings as v1-v4):
#   stop_by_eos >= 4/5 AND loops <= 1/5 AND held-out chat CE <= 2.3775.
set -uo pipefail
export PATH="/usr/local/bin:/usr/bin:/bin:$HOME/.local/bin"
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
PY=/home/yahya/hermes-env/bin/python
export OMP_NUM_THREADS=6 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export POOL_PATH=data/pool10M_shortbase/pool.jsonl
export POOL_VAL_FROM=data/pool10M/pool.jsonl
export POOL_EOS_W=20.0
export POOL_SHORT_P=0.9

echo "=== shortbase shortp eosw20 arm: v1 pool, POOL_SHORT_P 0.9, POOL_EOS_W 20, 12000 steps, lr 1e-5 ==="
POOL_SEED=1 POOL_SIZE=100M POOL_STEPS=12000 POOL_LR=1e-5 \
POOL_SRC=lens/runs/roll-CLEAN-CHAT-100M/best.pt \
POOL_OUT=lens/runs/roll-SHORTBASE-SHORTP-EOSW20-100M \
  nice -n 19 ionice -c 3 $PY -u train_pool.py > lens/runs/shortbase_shortp_eosw20_sft.log 2>&1
echo "shortbase shortp eosw20 sft rc=$?"
nice -n 19 ionice -c 3 $PY -u eval_speech.py lens/runs/roll-SHORTBASE-SHORTP-EOSW20-100M/best.pt > lens/runs/shortbase_shortp_eosw20_gate.txt 2>&1
echo "shortbase shortp eosw20 gate rc=$?"
nice -n 19 ionice -c 3 $PY -u eval_short_train.py lens/runs/roll-SHORTBASE-SHORTP-EOSW20-100M/best.pt 30 > lens/runs/shortbase_shortp_eosw20_selfcheck.txt 2>&1
echo "shortbase shortp eosw20 selfcheck rc=$?"
tail -1 lens/runs/shortbase_shortp_eosw20_gate.txt
tail -1 lens/runs/shortbase_shortp_eosw20_selfcheck.txt
