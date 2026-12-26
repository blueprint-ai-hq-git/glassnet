#!/bin/bash
# short_conv_chain.sh - 2026-12-26: SFT on the CONVERSATIONAL short-answer pool.
# Why: the first SHORT pool was 61.3% bare numeric answers -> collapse to one-token answers
# (docs/history/SHORT-SFT-COLLAPSE.md). This pool (23,115 rows: hh-rlhf 20,000 + csqa 3,000 +
# facts/smalltalk/gsm8k 115) has median answer 26 tok, max 64, always <eos>.
# PRE-REGISTERED GATE (written before launch):
#   PASS = some checkpoint has held-out chat CE < 3.4172 (the old arm's best, same val rows)
#          AND eval_speech stop_by_eos >= 4/5 AND loops <= 1/5.
#   FAIL otherwise. Val rows are the OLD pool's last 16 rows (POOL_VAL_FROM=pool_short) so CE is comparable.
set -uo pipefail
export PATH="/usr/local/bin:/usr/bin:/bin:$HOME/.local/bin"
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
PY=/home/yahya/hermes-env/bin/python
export OMP_NUM_THREADS=6 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export POOL_PATH=data/pool_short_conv/chat_short_conv.jsonl
export POOL_VAL_FROM=data/pool_short/chat_short.jsonl
export POOL_EOS_W=1.0

echo "=== stage SHORTCONV: SFT on conversational short-answer pool (1500 steps, lr 3e-5) ==="
POOL_SIZE=100M POOL_STEPS=1500 POOL_LR=3e-5 \
POOL_SRC=lens/runs/roll-CLEAN-CHAT-100M/best.pt \
POOL_OUT=lens/runs/roll-CLEAN-SHORTCONV-100M \
  $PY -u train_pool.py > lens/runs/short_conv_sft.log 2>&1
echo "shortconv sft rc=$?"

echo "=== speech gate ==="
$PY -u eval_speech.py lens/runs/roll-CLEAN-SHORTCONV-100M/final.pt > lens/runs/short_conv_gate.txt 2>&1
$PY -u eval_speech.py lens/runs/roll-CLEAN-SHORTCONV-100M/best.pt >> lens/runs/short_conv_gate.txt 2>&1
echo "gate done"
