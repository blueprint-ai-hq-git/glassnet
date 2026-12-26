#!/bin/bash
# short_conv_lr5e6_chain.sh - 2026-12-26: follow-up diagnostic after BOTH short arms peaked at step 249.
# Two different pools (61%-numeric, then 23k conversational rows), same base (roll-CLEAN-CHAT-100M/best.pt),
# same 16 val rows, SAME shape: held-out CE best at step 249 then rises; low-lr arm train CE stayed ~1.5
# (NOT memorised) yet held-out still diverged. So neither pool composition nor memorisation explains it.
# This arm only tests learning rate: lr 5e-6 (6x lower than 3e-5, 10x lower than 5e-5), 1000 steps.
# PRE-REGISTERED GATE (before results): PASS = some checkpoint held-out chat CE < 3.4172
#   AND eval_speech stop_by_eos >= 4/5 AND loops <= 1/5. FAIL otherwise.
set -uo pipefail
export PATH="/usr/local/bin:/usr/bin:/bin:$HOME/.local/bin"
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
PY=/home/yahya/hermes-env/bin/python
export OMP_NUM_THREADS=6 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export POOL_PATH=data/pool_short_conv/chat_short_conv.jsonl
export POOL_VAL_FROM=data/pool_short/chat_short.jsonl
export POOL_EOS_W=1.0

echo "=== stage SHORTCONV-LR5E6: 1000 steps, lr 5e-6, same conversational short pool ==="
POOL_SIZE=100M POOL_STEPS=1000 POOL_LR=5e-6 \
POOL_SRC=lens/runs/roll-CLEAN-CHAT-100M/best.pt \
POOL_OUT=lens/runs/roll-CLEAN-SHORTCONV-LR5E6-100M \
  $PY -u train_pool.py > lens/runs/short_conv_lr5e6_sft.log 2>&1
echo "lr5e6 sft rc=$?"

echo "=== speech gate ==="
$PY -u eval_speech.py lens/runs/roll-CLEAN-SHORTCONV-LR5E6-100M/best.pt > lens/runs/short_conv_lr5e6_gate.txt 2>&1
echo "gate done"
