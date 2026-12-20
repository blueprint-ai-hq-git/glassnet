#!/bin/bash
# clean_chain.sh - CLEAN 100M dense chain with the fixed per-row latent-bank forward
# (2026-12-20: forward_train used to share row 0's bank with all batch rows).
# Stage 1: base SFT 12k steps (fresh 100M, chat-heavy mix) -> roll-CLEAN-100M
# Stage 2: pool SFT 18k steps (10M verified pool)         -> roll-CLEAN-POOL-100M
# Stage 3: RL4 13k steps (cached batched GRPO, graded)     -> roll-CLEAN-RL-100M
# Every stage resumes from its own latest.pt; unit auto-restarts on failure.
set -uo pipefail
export PATH="/usr/local/bin:/usr/bin:/bin:$HOME/.local/bin"
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
PY=/home/yahya/hermes-env/bin/python
export OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
# game coexistence: nice 10 + 8 cores (2-9) so Vinegar/Roblox stays smooth
TS="taskset -c 2-9 nice -n 10"

if [ ! -f "lens/runs/roll-CLEAN-100M/final.pt" ]; then
  echo "=== stage1 clean base SFT ==="
  SPEAK_SIZE=100M SPEAK_STEPS=12000 SPEAK_LR=1e-4 SPEAK_OUT=lens/runs/roll-CLEAN-100M \
    $TS $PY -u dense_day_sft.py > lens/runs/clean_sft.log 2>&1
  echo "stage1 rc=$?"
fi
if [ ! -f "lens/runs/roll-CLEAN-POOL-100M/final.pt" ]; then
  echo "=== stage2 clean pool SFT (fixed pool: oasst2 answers + mask) ==="
  POOL_SIZE=100M POOL_STEPS=18000 POOL_LR=1e-4 \
  POOL_SRC=lens/runs/roll-CLEAN-100M/final.pt POOL_OUT=lens/runs/roll-CLEAN-POOL-100M \
    $TS $PY -u train_pool.py > lens/runs/clean_pool.log 2>&1
  echo "stage2 rc=$?"
fi
if [ -f "lens/runs/roll-CLEAN-POOL-100M/final.pt" ] && \
   [ ! -f "lens/runs/roll-CLEAN-RL-100M/final.pt" ]; then
  echo "=== stage3 clean RL4 ==="
  RL4_SIZE=100M RL4_STEPS=13000 RL4_LR=5e-5 RL4_K=4 RL4_MAX_NEW=64 \
  RL4_SRC=lens/runs/roll-CLEAN-POOL-100M/final.pt RL4_OUT=lens/runs/roll-CLEAN-RL-100M \
    $TS $PY -u rl4_dense.py > lens/runs/clean_rl.log 2>&1
  echo "stage3 rc=$?"
fi
echo "[clean chain] all stages done"
