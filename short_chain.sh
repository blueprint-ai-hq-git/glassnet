#!/bin/bash
# short_chain.sh - 2026-12-26: SFT on the SHORT-answer chat pool + speech gate.
# Fixes the real bug: the chat model looped and never emitted <eos> because every
# row in the 200M chat pool had a LONG answer (median 1612 tokens).
set -uo pipefail
export PATH="/usr/local/bin:/usr/bin:/bin:$HOME/.local/bin"
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
PY=/home/yahya/hermes-env/bin/python
export OMP_NUM_THREADS=6 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export POOL_PATH=data/pool_short/chat_short.jsonl
export POOL_VAL_FROM=data/pool_short/chat_short.jsonl
export POOL_EOS_W=1.0

echo "=== stage SHORT: SFT on short-answer chat pool (4000 steps, lr 5e-5) ==="
POOL_SIZE=100M POOL_STEPS=4000 POOL_LR=5e-5 \
POOL_SRC=lens/runs/roll-CLEAN-CHAT-100M/best.pt \
POOL_OUT=lens/runs/roll-CLEAN-SHORT-100M \
  $PY -u train_pool.py > lens/runs/short_sft.log 2>&1
echo "short sft rc=$?"

echo "=== speech gate ==="
$PY -u eval_speech.py lens/runs/roll-CLEAN-SHORT-100M/final.pt > lens/runs/short_gate.txt 2>&1
$PY -u eval_speech.py lens/runs/roll-CLEAN-SHORT-100M/best.pt >> lens/runs/short_gate.txt 2>&1
echo "gate done"
