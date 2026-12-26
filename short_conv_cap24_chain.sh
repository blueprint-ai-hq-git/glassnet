#!/bin/bash
# short_conv_cap24_chain.sh - 2026-12-26: cap-24-token pool arm, EOSW=4.0, lr 5e-6, 750 steps.
# Measured today (same 16 val rows, base roll-CLEAN-CHAT-100M/best.pt, 750 steps lr 5e-6):
#   pool conv (ans median 26, max 64):  EOSW 1.0 -> CE 3.2965, stop 1/5 loops 2/5
#                                       EOSW 4.0 -> CE 3.2608, stop 2/5 loops 4/5
#                                       EOSW 16  -> CE 3.2495, stop 2/5 loops 3/5  (eos weight plateaued)
# The failing probes loop on templated sentences; the stopping ones are single-sentence answers.
# This arm caps answers at 24 tokens (10,881 of 23,115 rows; build_short_conv24.py, eos share of
# answer tokens 0.036 -> 0.086, measured by build_short_conv24.py) and keeps EOSW=4.0 (the setting that helped both numbers most).
# PRE-REGISTERED GATE (before results): PASS = some checkpoint held-out chat CE < 3.2495
#   AND eval_speech stop_by_eos >= 4/5 AND loops <= 1/5. FAIL otherwise.
set -uo pipefail
export PATH="/usr/local/bin:/usr/bin:/bin:$HOME/.local/bin"
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
PY=/home/yahya/hermes-env/bin/python
export OMP_NUM_THREADS=6 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export POOL_PATH=data/pool_short_conv24/chat_short_conv24.jsonl
export POOL_VAL_FROM=data/pool_short/chat_short.jsonl
export POOL_EOS_W=4.0

echo "=== stage SHORTCONV-CAP24: 750 steps, lr 5e-6, POOL_EOS_W=4.0, answers <= 24 tok ==="
POOL_SIZE=100M POOL_STEPS=750 POOL_LR=5e-6 \
POOL_SRC=lens/runs/roll-CLEAN-CHAT-100M/best.pt \
POOL_OUT=lens/runs/roll-CLEAN-SHORTCONV-CAP24-100M \
  $PY -u train_pool.py > lens/runs/short_conv_cap24_sft.log 2>&1
echo "cap24 sft rc=$?"

echo "=== speech gate + in-pool stop probe ==="
$PY -u eval_speech.py lens/runs/roll-CLEAN-SHORTCONV-CAP24-100M/best.pt > lens/runs/short_conv_cap24_gate.txt 2>&1
$PY -u eval_pool_stop.py lens/runs/roll-CLEAN-SHORTCONV-CAP24-100M/best.pt >> lens/runs/short_conv_cap24_gate.txt 2>&1
echo "gate done"
