#!/bin/bash
# morning_chain.sh - the 2026-12-19 day plan, chained automatically:
# 1) wait for the running 12k-step SFT to finish (final.pt)
# 2) run pool-SFT (10M NEW verified tokens)  3) run RL2 (10M-token loop, graded reward)
# All phases resume from latest.pt after any shutdown; unit auto-restarts on failure.
cd "/run/media/yahya/HARD DISK 4/GlassNet"
PY=/home/yahya/hermes-env/bin/python
export OMP_NUM_THREADS=6 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

while [ ! -f "lens/runs/roll-SPEAK-100M/final.pt" ]; do
  systemctl --user is-active --quiet glassnet-dense-100m.service || \
    systemctl --user start glassnet-dense-100m.service
  sleep 60
done
echo "[chain] SFT-12k done - starting pool-SFT (10M new tokens)"
$PY -u train_pool.py > lens/runs/pool_sft.log 2>&1
echo "[chain] pool-SFT exit: $?"
echo "[chain] starting RL2 (10M-token loop, graded reward, orca-math+gsm8k+synth)"
$PY -u rl2_dense.py > lens/runs/rl2_100m.log 2>&1
echo "[chain] RL2 exit: $?"
