#!/bin/bash
# chat_rl_chain.sh - 2026-12-24: RL on top of the chat SFT model (roll-CLEAN-CHAT-100M/final.pt).
# Goal: 10,000 steps of GRPO with strict reward (no noise, graded math, rep penalty, EOS stop reward)
# to fix the repetition/looping behavior and teach the model to stop cleanly.
set -uo pipefail
export PATH="/usr/local/bin:/usr/bin:/bin:$HOME/.local/bin"
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
PY=/home/yahya/hermes-env/bin/python
export OMP_NUM_THREADS=6 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

echo "=== stage C: RL on top of chat SFT ==="
RL4_SIZE=100M RL4_STEPS=10000 RL4_LR=5e-5 RL4_K=4 RL4_MAX_NEW=64 \
RL4_SRC=lens/runs/roll-CLEAN-CHAT-100M/final.pt RL4_OUT=lens/runs/roll-CHAT-RL-100M \
  $PY -u rl4_dense.py > lens/runs/chat_rl.log 2>&1
echo "rl rc=$?"
