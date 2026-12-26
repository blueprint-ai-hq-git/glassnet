#!/bin/bash
# short_conv_eosw4_chain.sh - 2026-12-26: EOS-weight arm at the lr/window that worked.
# Facts measured today (same 16 val rows, base roll-CLEAN-CHAT-100M/best.pt, pool chat_short_conv.jsonl):
#   lr 5e-5 4000st -> CE 3.7275 -> 3.4172(249) -> 7.3423 final   (old short pool, 61% numeric)
#   lr 3e-5 1500st -> CE 3.7275 -> 3.5892(249) -> 5.3093 final   (conv pool)
#   lr 5e-6 1000st -> CE 3.7275 -> 3.4072(249) -> 3.2965(749) -> 3.3107(999)   <-- best so far
#   lr 5e-6 +2500st from that 749 best -> 3.3745(249) -> 3.8919(2499)  (diverges even at 5e-6 once past ~750 steps)
#   its gate: stop_by_eos 0/5 loops 5/5, also 0/5 on in-pool prompts -> <eos> is simply not being emitted.
# eos id=2 is correct in the tokenizer/pool and sample_rows stops ONLY on id 2 (verified this run), so the
# stop target is present but weighted 1x among ~26 answer tokens (~4% of loss). train_pool.py already has
# POOL_EOS_W for exactly this. This arm changes ONE thing: POOL_EOS_W=4, lr 5e-6, 750 steps (the window where CE fell).
# PRE-REGISTERED GATE (before results): PASS = some checkpoint held-out chat CE < 3.2965
#   AND eval_speech stop_by_eos >= 4/5 AND loops <= 1/5. FAIL otherwise.
set -uo pipefail
export PATH="/usr/local/bin:/usr/bin:/bin:$HOME/.local/bin"
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
PY=/home/yahya/hermes-env/bin/python
export OMP_NUM_THREADS=6 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export POOL_PATH=data/pool_short_conv/chat_short_conv.jsonl
export POOL_VAL_FROM=data/pool_short/chat_short.jsonl
export POOL_EOS_W=4.0

echo "=== stage SHORTCONV-EOSW4: 750 steps, lr 5e-6, POOL_EOS_W=4.0 ==="
POOL_SIZE=100M POOL_STEPS=750 POOL_LR=5e-6 \
POOL_SRC=lens/runs/roll-CLEAN-CHAT-100M/best.pt \
POOL_OUT=lens/runs/roll-CLEAN-SHORTCONV-EOSW4-100M \
  $PY -u train_pool.py > lens/runs/short_conv_eosw4_sft.log 2>&1
echo "eosw4 sft rc=$?"

echo "=== speech gate + in-pool stop probe ==="
$PY -u eval_speech.py lens/runs/roll-CLEAN-SHORTCONV-EOSW4-100M/best.pt > lens/runs/short_conv_eosw4_gate.txt 2>&1
$PY -u eval_speech.py lens/runs/roll-CLEAN-SHORTCONV-EOSW4-100M/final.pt >> lens/runs/short_conv_eosw4_gate.txt 2>&1
$PY -u eval_pool_stop.py lens/runs/roll-CLEAN-SHORTCONV-EOSW4-100M/best.pt >> lens/runs/short_conv_eosw4_gate.txt 2>&1
echo "gate done"
