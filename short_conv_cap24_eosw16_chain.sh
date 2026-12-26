#!/bin/bash
# short_conv_cap24_eosw16_chain.sh - 2026-12-26: cap-24 pool + POOL_EOS_W=16 (single variable vs the 3.1067 arm).
# Measured today (same 16 val rows, base roll-CLEAN-CHAT-100M/best.pt, 750 steps, lr 5e-6):
#   cap24 pool + EOSW=4  -> CE 3.1067 @749, eval_speech stop 3/5 loops 0/5   <-- current best
#   cap24 pool + 750 more steps from that best -> 3.1557 (249) -> 3.1803 (749), stop 3/5 loops 2/5 (DIVERGES; 750 steps is the ceiling)
# So on the cap24 pool the only untested EOS weight is higher than 4; on the 23k pool EOSW 4->16 gave CE 3.2608 -> 3.2495.
# This arm: cap24 pool, POOL_EOS_W=16.0, 750 steps, lr 5e-6, from the same base.
# PRE-REGISTERED GATE (before results): PASS = some checkpoint held-out chat CE < 3.1067
#   AND eval_speech stop_by_eos >= 4/5 AND loops <= 1/5. FAIL otherwise.
set -uo pipefail
export PATH="/usr/local/bin:/usr/bin:/bin:$HOME/.local/bin"
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
PY=/home/yahya/hermes-env/bin/python
export OMP_NUM_THREADS=6 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export POOL_PATH=data/pool_short_conv24/chat_short_conv24.jsonl
export POOL_VAL_FROM=data/pool_short/chat_short.jsonl
export POOL_EOS_W=16.0

echo "=== stage SHORTCONV-CAP24-EOSW16: 750 steps, lr 5e-6, POOL_EOS_W=16.0 ==="
POOL_SIZE=100M POOL_STEPS=750 POOL_LR=5e-6 \
POOL_SRC=lens/runs/roll-CLEAN-CHAT-100M/best.pt \
POOL_OUT=lens/runs/roll-CLEAN-SHORTCONV-CAP24-EOSW16-100M \
  $PY -u train_pool.py > lens/runs/short_conv_cap24_eosw16_sft.log 2>&1
echo "cap24 eosw16 sft rc=$?"

echo "=== speech gate + in-pool stop probe ==="
$PY -u eval_speech.py lens/runs/roll-CLEAN-SHORTCONV-CAP24-EOSW16-100M/best.pt > lens/runs/short_conv_cap24_eosw16_gate.txt 2>&1
$PY -u eval_pool_stop.py lens/runs/roll-CLEAN-SHORTCONV-CAP24-EOSW16-100M/best.pt >> lens/runs/short_conv_cap24_eosw16_gate.txt 2>&1
echo "gate done"
