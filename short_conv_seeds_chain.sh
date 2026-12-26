#!/bin/bash
# short_conv_seeds_chain.sh - 2026-12-26: 3 seeds of the best recipe (CAP24 pool, EOSW=4, 750 steps, lr 5e-6).
# Why: every arm today ran with one fixed data stream (np.random.default_rng(31) in train_pool.py) and the
# gate moved 3/5 -> 1/5 between two pools that differ by 9 rows (CAP24 10,881 rows vs CAP24C 10,890 rows),
# so a single-seed gate number is not trustworthy. train_pool.py now reads POOL_SEED (default 31 = old stream).
# Deliverable: per-seed held-out CE (best), stop_by_eos, loops on the same 16 val rows and the same base.
# PRE-REGISTERED READING: the recipe "stops" only if >= 2 of 3 seeds have stop_by_eos >= 4/5 and loops <= 1/5
#   with held-out CE < 3.7275 (the base). Report all three seeds; no seed gets dropped.
set -uo pipefail
export PATH="/usr/local/bin:/usr/bin:/bin:$HOME/.local/bin"
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
PY=/home/yahya/hermes-env/bin/python
export OMP_NUM_THREADS=6 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export POOL_PATH=data/pool_short_conv24/chat_short_conv24.jsonl
export POOL_VAL_FROM=data/pool_short/chat_short.jsonl
export POOL_EOS_W=4.0

for S in 31 32 33; do
  echo "=== seed $S: CAP24 conv pool, 750 steps, lr 5e-6, EOSW=4.0 ==="
  POOL_SEED=$S POOL_SIZE=100M POOL_STEPS=750 POOL_LR=5e-6 \
  POOL_SRC=lens/runs/roll-CLEAN-CHAT-100M/best.pt \
  POOL_OUT=lens/runs/roll-CLEAN-SHORTCONV-SEED${S}-100M \
    $PY -u train_pool.py > lens/runs/short_conv_seed${S}_sft.log 2>&1
  echo "seed $S sft rc=$?"
  $PY -u eval_speech.py lens/runs/roll-CLEAN-SHORTCONV-SEED${S}-100M/best.pt > lens/runs/short_conv_seed${S}_gate.txt 2>&1
  echo "seed $S gate done"
done
