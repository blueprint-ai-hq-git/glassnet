#!/bin/bash
# shortbase2_chain.sh - 2026-12-26: second base-pool fix arm. Same recipe as shortbase_chain.sh but the
# short-direct share of the chat track is raised 22.0% -> 48.80% (5,266 fresh short rows vs 1,555).
# Why: docs/history/SHORT-STOP-LADDER.md. v1 (22% short chat rows) still stopped 1/5 (only arith).
# Pool: data/pool10M_shortbase2/pool.jsonl (build_shortbase2_pool.py; log lens/runs/shortbase2_pool_build.txt;
# base 13,546 rows byte-for-byte + 5,266 fresh short direct-answer rows, answers median 4 tok max 23,
# 0 gate probes present).
# Arm: from roll-CLEAN-CHAT-100M/best.pt, 3000 steps, lr 1e-5, POOL_EOS_W=1, POOL_SEED=1,
# POOL_VAL_FROM=data/pool10M/pool.jsonl so the held-out val is IDENTICAL to base and v1 runs.
# PRE-REGISTERED GATE (before the run, written in docs/history/SHORT-STOP-LADDER.md):
#   stop_by_eos >= 4/5 AND loops <= 1/5 on eval_speech.py's 5 probes AND held-out chat CE <= 2.3775.
set -uo pipefail
export PATH="/usr/local/bin:/usr/bin:/bin:$HOME/.local/bin"
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
PY=/home/yahya/hermes-env/bin/python
export OMP_NUM_THREADS=6 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export POOL_PATH=data/pool10M_shortbase2/pool.jsonl
export POOL_VAL_FROM=data/pool10M/pool.jsonl
export POOL_EOS_W=1.0

echo "=== shortbase2 arm: base pool + 5266 short-direct rows (48.8% of chat track), 3000 steps, lr 1e-5 ==="
POOL_SEED=1 POOL_SIZE=100M POOL_STEPS=3000 POOL_LR=1e-5 \
POOL_SRC=lens/runs/roll-CLEAN-CHAT-100M/best.pt \
POOL_OUT=lens/runs/roll-SHORTBASE2-100M \
  nice -n 19 ionice -c 3 $PY -u train_pool.py > lens/runs/shortbase2_sft.log 2>&1
echo "shortbase2 sft rc=$?"
nice -n 19 ionice -c 3 $PY -u eval_speech.py lens/runs/roll-SHORTBASE2-100M/best.pt > lens/runs/shortbase2_gate.txt 2>&1
echo "shortbase2 gate rc=$?"
tail -1 lens/runs/shortbase2_gate.txt
