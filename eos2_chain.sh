#!/bin/bash
# eos2_chain.sh - 2026-12-22 round 2: push the <eos> stop signal.
# evidence: EOS-SFT 6k -> stop_by_eos 2/5 (was 0/5); RL on top -> mean_r 0.200 all-equal
# (zero advantage, gn 0.0, math 0.00) => RL wasted; killed at step 8450.
# round 2 = EOS-weighted SFT continuation from the EOS-SFT final (loss weight x4 on
# every id==2 target), 4000 steps.
set -uo pipefail
export PATH="/usr/local/bin:/usr/bin:/bin:$HOME/.local/bin"
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
PY=/home/yahya/hermes-env/bin/python
export OMP_NUM_THREADS=6 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

POOL_SIZE=100M POOL_STEPS=4000 POOL_LR=8e-5 POOL_EOS_W=4 \
POOL_SRC=lens/runs/roll-CLEAN-EOS-100M/final.pt POOL_OUT=lens/runs/roll-CLEAN-EOS2-100M \
  $PY -u train_pool.py > lens/runs/eos2_sft.log 2>&1
echo "[eos2 chain] sft rc=$?"
