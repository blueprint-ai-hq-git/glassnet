#!/bin/bash
# short_conv_eosw16_chain.sh - 2026-12-26: EOS-weight ladder, POOL_EOS_W 4 -> 16, everything else held fixed.
# Measured today on the same 16 val rows, base roll-CLEAN-CHAT-100M/best.pt, pool chat_short_conv.jsonl (23,115 rows):
#   EOSW=1.0, 750st, lr 5e-6 -> CE 3.2965 (749), eval_speech stop_by_eos 1/5 loops 2/5
#   EOSW=4.0, 750st, lr 5e-6 -> CE 3.2608 (749), eval_speech stop_by_eos 2/5 loops 4/5   <-- current best CE
#   (in-pool stop probe 1/5; both prompt formats 2/5 -> prompt format not the cause)
# Direction of both numbers is favourable with EOS weight up, so this arm only raises POOL_EOS_W to 16.0.
# PRE-REGISTERED GATE (before results): PASS = some checkpoint held-out chat CE < 3.2608
#   AND eval_speech stop_by_eos >= 4/5 AND loops <= 1/5. FAIL otherwise.
set -uo pipefail
export PATH="/usr/local/bin:/usr/bin:/bin:$HOME/.local/bin"
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
PY=/home/yahya/hermes-env/bin/python
export OMP_NUM_THREADS=6 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export POOL_PATH=data/pool_short_conv/chat_short_conv.jsonl
export POOL_VAL_FROM=data/pool_short/chat_short.jsonl
export POOL_EOS_W=16.0

echo "=== stage SHORTCONV-EOSW16: 750 steps, lr 5e-6, POOL_EOS_W=16.0 ==="
POOL_SIZE=100M POOL_STEPS=750 POOL_LR=5e-6 \
POOL_SRC=lens/runs/roll-CLEAN-CHAT-100M/best.pt \
POOL_OUT=lens/runs/roll-CLEAN-SHORTCONV-EOSW16-100M \
  $PY -u train_pool.py > lens/runs/short_conv_eosw16_sft.log 2>&1
echo "eosw16 sft rc=$?"

echo "=== speech gate + in-pool stop probe ==="
$PY -u eval_speech.py lens/runs/roll-CLEAN-SHORTCONV-EOSW16-100M/best.pt > lens/runs/short_conv_eosw16_gate.txt 2>&1
$PY -u eval_pool_stop.py lens/runs/roll-CLEAN-SHORTCONV-EOSW16-100M/best.pt >> lens/runs/short_conv_eosw16_gate.txt 2>&1
echo "gate done"
