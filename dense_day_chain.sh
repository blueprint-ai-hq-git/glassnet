#!/bin/bash
# dense_day_chain.sh - waits for the SFT to finish (final.pt), then launches RL honest phase
cd "/run/media/yahya/HARD DISK 4/GlassNet"
F=lens/runs/roll-SPEAK-50M/final.pt
for i in $(seq 1 360); do
  if [ -f "$F" ]; then break; fi
  sleep 60
done
if [ ! -f "$F" ]; then echo "SFT final.pt never appeared"; exit 1; fi
echo "[chain] SFT final found - starting RL"
env OMP_NUM_THREADS=2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 RL_STEPS=1500 \
  /home/yahya/hermes-env/bin/python -u rl_dense.py > lens/runs/rl_dense.log 2>&1
echo "[chain] RL exit: $?"
