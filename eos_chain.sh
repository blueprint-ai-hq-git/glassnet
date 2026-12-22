#!/bin/bash
# eos_chain.sh - 2026-12-22 fix chain after the internal autopsy (diag_autopsy.py):
#   root cause fixes: (1) bpe.encode didn't split on <eos> -> id 2 never existed;
#   (2) pool had 0/13546 rows with <eos>; (3) loss mask never trained EOS targets;
#   (4) train_pool trained only the first 1023 tokens of each row (chunks[:2]).
# Stage A: EOS-discipline SFT from pool-final (CE 2.0660) -> roll-CLEAN-EOS-100M  (6k steps)
# Stage B: RL4 strict reward (no any-number hack, fmt=stopped, rep loop detector,
#          easy 2-digit curriculum)                    -> roll-CLEAN-RL2-100M (13k steps)
set -uo pipefail
export PATH="/usr/local/bin:/usr/bin:/bin:$HOME/.local/bin"
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
PY=/home/yahya/hermes-env/bin/python
export OMP_NUM_THREADS=6 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

if [ ! -f "lens/runs/roll-CLEAN-EOS-100M/final.pt" ]; then
  echo "=== stage A: EOS-discipline SFT ==="
  POOL_SIZE=100M POOL_STEPS=6000 POOL_LR=8e-5 \
  POOL_SRC=lens/runs/roll-CLEAN-POOL-100M/final.pt POOL_OUT=lens/runs/roll-CLEAN-EOS-100M \
    $PY -u train_pool.py > lens/runs/eos_sft.log 2>&1
  echo "stageA rc=$?"
fi
if [ -f "lens/runs/roll-CLEAN-EOS-100M/final.pt" ] && \
   [ ! -f "lens/runs/roll-CLEAN-RL2-100M/final.pt" ]; then
  echo "=== stage B: RL4 strict reward ==="
  RL4_SIZE=100M RL4_STEPS=13000 RL4_LR=5e-5 RL4_K=4 RL4_MAX_NEW=64 \
  RL4_SRC=lens/runs/roll-CLEAN-EOS-100M/final.pt RL4_OUT=lens/runs/roll-CLEAN-RL2-100M \
    $PY -u rl4_dense.py > lens/runs/eos_rl.log 2>&1
  echo "stageB rc=$?"
fi
echo "[eos chain] done"
