#!/bin/bash
# eos3_chain.sh - 2026-12-22 round 3 (recovery after the 2h idle gap).
# Evidence: EOS2 (x4 eos loss weight) HURT: val 2.4741 vs 2.3183, stop 1/5 vs 2/5.
# Best model = roll-CLEAN-EOS-100M/final.pt (val 2.3183, stop 2/5).
# Stage A: plain SFT continuation from EOS1 final, NO eos weighting, 6000 steps lr 5e-5
#          -> roll-CLEAN-EOS3-100M ; then speech gate -> lens/runs/eos3_gate.txt
# Stage B: auto-continue 6000 more steps -> roll-CLEAN-EOS4-100M ; gate -> eos4_gate.txt
# (so the machine stays busy until ~21:30 even without a message)
set -uo pipefail
export PATH="/usr/local/bin:/usr/bin:/bin:$HOME/.local/bin"
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
PY=/home/yahya/hermes-env/bin/python
export OMP_NUM_THREADS=6 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

if [ ! -f "lens/runs/roll-CLEAN-EOS3-100M/final.pt" ]; then
  echo "=== stage A: SFT continue 6000 (EOS3) ==="
  POOL_SIZE=100M POOL_STEPS=6000 POOL_LR=5e-5 \
  POOL_SRC=lens/runs/roll-CLEAN-EOS-100M/final.pt POOL_OUT=lens/runs/roll-CLEAN-EOS3-100M \
    $PY -u train_pool.py > lens/runs/eos3_sft.log 2>&1
  echo "stageA rc=$?"
  $PY -u eval_speech.py lens/runs/roll-CLEAN-EOS3-100M/final.pt > lens/runs/eos3_gate.txt 2>&1
fi
if [ -f "lens/runs/roll-CLEAN-EOS3-100M/final.pt" ] && [ ! -f "lens/runs/roll-CLEAN-EOS4-100M/final.pt" ]; then
  echo "=== stage B: SFT continue 6000 (EOS4) ==="
  POOL_SIZE=100M POOL_STEPS=6000 POOL_LR=5e-5 \
  POOL_SRC=lens/runs/roll-CLEAN-EOS3-100M/final.pt POOL_OUT=lens/runs/roll-CLEAN-EOS4-100M \
    $PY -u train_pool.py > lens/runs/eos4_sft.log 2>&1
  echo "stageB rc=$?"
  $PY -u eval_speech.py lens/runs/roll-CLEAN-EOS4-100M/final.pt > lens/runs/eos4_gate.txt 2>&1
fi
echo "[eos3 chain] done"
