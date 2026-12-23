#!/bin/bash
# redo_chain.sh - 2026-12-23 THE PLAN: redo pool-SFT from the BASE-SFT checkpoint on
# the corrected pool (rows with <eos>, tokenizer fixed, loss-mask fixed, chunk-window fixed).
# Why: every checkpoint we fine-tuned (pool final, EOS1/2/3/4) descends from the OLD
# EOS-less pool training -> pollution; patching further only degraded (val 2.32 -> 2.40 -> 2.56).
# Stage A: 18000 steps from roll-CLEAN-100M/final.pt (base SFT, CE 4.12), lr 1e-4 (the
#          original pool recipe) -> roll-CLEAN-POOL2-100M ; then speech gate -> pool2_gate.txt
# Stage B: gentle 6000-step continuation lr 3e-5 -> roll-CLEAN-POOL3-100M ; gate -> pool3_gate.txt
# (auto-chained so a reboot or a finished stage never leaves the machine idle)
set -uo pipefail
export PATH="/usr/local/bin:/usr/bin:/bin:$HOME/.local/bin"
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
PY=/home/yahya/hermes-env/bin/python
export OMP_NUM_THREADS=6 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

if [ ! -f "lens/runs/roll-CLEAN-POOL2-100M/final.pt" ]; then
  echo "=== stage A: REDO pool-SFT from base (18k steps, corrected pool) ==="
  POOL_SIZE=100M POOL_STEPS=18000 POOL_LR=1e-4 \
  POOL_SRC=lens/runs/roll-CLEAN-100M/final.pt POOL_OUT=lens/runs/roll-CLEAN-POOL2-100M \
    $PY -u train_pool.py > lens/runs/pool2_sft.log 2>&1
  echo "stageA rc=$?"
  $PY -u eval_speech.py lens/runs/roll-CLEAN-POOL2-100M/final.pt > lens/runs/pool2_gate.txt 2>&1
fi
if [ -f "lens/runs/roll-CLEAN-POOL2-100M/final.pt" ] && \
   [ ! -f "lens/runs/roll-CLEAN-POOL3-100M/final.pt" ]; then
  echo "=== stage B: gentle continuation 6000 lr 3e-5 ==="
  POOL_SIZE=100M POOL_STEPS=6000 POOL_LR=3e-5 \
  POOL_SRC=lens/runs/roll-CLEAN-POOL2-100M/final.pt POOL_OUT=lens/runs/roll-CLEAN-POOL3-100M \
    $PY -u train_pool.py > lens/runs/pool3_sft.log 2>&1
  echo "stageB rc=$?"
  $PY -u eval_speech.py lens/runs/roll-CLEAN-POOL3-100M/final.pt > lens/runs/pool3_gate.txt 2>&1
fi
echo "[redo chain] done"
