#!/bin/bash
# short_conv_seed33r_chain.sh - 2026-12-26: rerun of seed 33 only, the arm that crashed mid-checkpoint when
# DISK 4 was 100% full (lens/runs/short_conv_seed33_sft.log, best.pt truncated at 207,845,376 bytes).
# Same recipe as short_conv_seeds_chain.sh (CAP24 pool, 750 steps, lr 5e-6, EOSW=4.0, POOL_SEED=33);
# only the output dir/log names get an "r" suffix so the crash evidence is not overwritten.
# Disk checked at launch: df -h /dev/sdc5 -> 84% used, 76G avail.
# Holds the pre-registered 3-seed gate from short_conv_seeds_chain.sh: stop >= 4/5 and loops <= 1/5
# on >= 2 of 3 seeds, held-out CE < 3.7275. Seeds 31/32 already measured (stop 1/5, 2/5) -> gate already FAIL;
# this run only completes the record.
set -uo pipefail
export PATH="/usr/local/bin:/usr/bin:/bin:$HOME/.local/bin"
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
PY=/home/yahya/hermes-env/bin/python
export OMP_NUM_THREADS=6 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export POOL_PATH=data/pool_short_conv24/chat_short_conv24.jsonl
export POOL_VAL_FROM=data/pool_short/chat_short.jsonl
export POOL_EOS_W=4.0

echo "=== seed 33 RERUN: CAP24 conv pool, 750 steps, lr 5e-6, EOSW=4.0 ==="
POOL_SEED=33 POOL_SIZE=100M POOL_STEPS=750 POOL_LR=5e-6 \
POOL_SRC=lens/runs/roll-CLEAN-CHAT-100M/best.pt \
POOL_OUT=lens/runs/roll-CLEAN-SHORTCONV-SEED33R-100M \
  nice -n 19 ionice -c 3 $PY -u train_pool.py > lens/runs/short_conv_seed33r_sft.log 2>&1
echo "seed 33r sft rc=$?"
nice -n 19 ionice -c 3 $PY -u eval_speech.py lens/runs/roll-CLEAN-SHORTCONV-SEED33R-100M/best.pt > lens/runs/short_conv_seed33r_gate.txt 2>&1
echo "seed 33r gate done rc=$?"
