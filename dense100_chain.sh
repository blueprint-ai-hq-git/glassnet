#!/bin/bash
# dense100_chain.sh - waits for the old RL chain to end, then launches the 100M dense SFT
cd "/run/media/yahya/HARD DISK 4/GlassNet"
while systemctl --user is-active --quiet glassnet-dense-rl-chain.service; do sleep 30; done
env OMP_NUM_THREADS=2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  SPEAK_SIZE=100M SPEAK_STEPS=12000 SPEAK_LR=1e-4 \
  /home/yahya/hermes-env/bin/python -u dense_day_sft.py > lens/runs/dense100_sft.log 2>&1
echo "100M SFT exit: $?"
