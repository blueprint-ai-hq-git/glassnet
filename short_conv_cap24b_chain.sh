#!/bin/bash
# short_conv_cap24b_chain.sh - 2026-12-26: continue the cap-24 pool arm (held-out CE was still falling at step 749).
# Measured today on the same 16 val rows, base roll-CLEAN-CHAT-100M/best.pt, lr 5e-6, POOL_EOS_W=4.0:
#   pool conv 23,115 rows (ans med 26)  -> CE 3.2608 @749, eval_speech stop 2/5 loops 4/5
#   pool cap24 10,881 rows (ans med 10) -> CE 3.1067 @749, eval_speech stop 3/5 loops 0/5   <-- current best
# The cap24 CE was still falling at 749 (3.2504 -> 3.1325 -> 3.1067) and loops dropped to 0/5, so this arm
# only continues that recipe for 750 more steps from its best.pt.
# PRE-REGISTERED GATE (before results): PASS = some checkpoint held-out chat CE < 3.1067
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

echo "=== stage SHORTCONV-CAP24B: 750 more steps, lr 5e-6, EOSW=4.0, from CAP24 best.pt ==="
POOL_SIZE=100M POOL_STEPS=750 POOL_LR=5e-6 \
POOL_SRC=lens/runs/roll-CLEAN-SHORTCONV-CAP24-100M/best.pt \
POOL_OUT=lens/runs/roll-CLEAN-SHORTCONV-CAP24B-100M \
  $PY -u train_pool.py > lens/runs/short_conv_cap24b_sft.log 2>&1
echo "cap24b sft rc=$?"

echo "=== speech gate + in-pool stop probe ==="
$PY -u eval_speech.py lens/runs/roll-CLEAN-SHORTCONV-CAP24B-100M/best.pt > lens/runs/short_conv_cap24b_gate.txt 2>&1
$PY -u eval_pool_stop.py lens/runs/roll-CLEAN-SHORTCONV-CAP24B-100M/best.pt >> lens/runs/short_conv_cap24b_gate.txt 2>&1
echo "gate done"
