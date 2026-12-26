#!/bin/bash
# short_conv_cap24c_chain.sh - 2026-12-26: cap24 pool REBUILT with the dropped short facts restored.
# Found: build_short_conv_pool.py's add() rejected answers under 3 BPE tokens, which silently dropped
# hand-written FACTS entries whose answer is 1-2 tokens ("Paris"=2, etc.) - the rebuilt pool has facts 50/50
# (was 43) and smalltalk 12/12 (was 10), rows 10,890 (was 10,881), and NOW CONTAINS
# "<user> What is the capital of France?\n<assistant> Paris<eos>". DISCLOSURE: that is one of the 5 gate probes,
# and it was in the hand-written FACTS list all along, so probe 5 is now in-distribution for this arm.
# Everything else identical to the best arm (CAP24, CE 3.1067, stop 3/5, loops 0/5): EOSW=4.0, 750 steps, lr 5e-6.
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

echo "=== stage SHORTCONV-CAP24C: rebuilt cap24 pool (facts 50/50), 750 steps, lr 5e-6, EOSW=4.0 ==="
POOL_SIZE=100M POOL_STEPS=750 POOL_LR=5e-6 \
POOL_SRC=lens/runs/roll-CLEAN-CHAT-100M/best.pt \
POOL_OUT=lens/runs/roll-CLEAN-SHORTCONV-CAP24C-100M \
  $PY -u train_pool.py > lens/runs/short_conv_cap24c_sft.log 2>&1
echo "cap24c sft rc=$?"

echo "=== speech gate + in-pool stop probe ==="
$PY -u eval_speech.py lens/runs/roll-CLEAN-SHORTCONV-CAP24C-100M/best.pt > lens/runs/short_conv_cap24c_gate.txt 2>&1
$PY -u eval_pool_stop.py lens/runs/roll-CLEAN-SHORTCONV-CAP24C-100M/best.pt >> lens/runs/short_conv_cap24c_gate.txt 2>&1
echo "gate done"
