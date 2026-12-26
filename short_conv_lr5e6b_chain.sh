#!/bin/bash
# short_conv_lr5e6b_chain.sh - 2026-12-26: CONTINUE the lr 5e-6 arm (best was still falling at step 749).
# Previous arm roll-CLEAN-SHORTCONV-LR5E6-100M: held-out CE 3.7275 -> 3.4072 (249) -> 3.3604 (499) -> 3.2965 (749)
#   -> 3.3107 (999); best 3.2965. So lr 5e-6 fixed the divergence (3e-5 and 5e-5 both diverged after 249).
# Gate on that arm still failed on stopping: eval_speech stop_by_eos 1/5, loops 2/5 on best.pt.
# eval_pool_stop.py showed the same 1/5 stop on IN-POOL prompts and identical answers with/without the newline
# in the prompt, so the gate's prompt format is not the cause: <eos> is just weakly learned at 1000 steps.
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
export POOL_EOS_W=1.0

echo "=== stage SHORTCONV-LR5E6B: 2500 more steps at lr 5e-6 from LR5E6 best.pt ==="
POOL_SIZE=100M POOL_STEPS=2500 POOL_LR=5e-6 \
POOL_SRC=lens/runs/roll-CLEAN-SHORTCONV-LR5E6-100M/best.pt \
POOL_OUT=lens/runs/roll-CLEAN-SHORTCONV-LR5E6B-100M \
  $PY -u train_pool.py > lens/runs/short_conv_lr5e6b_sft.log 2>&1
echo "lr5e6b sft rc=$?"

echo "=== speech gate + in-pool stop probe ==="
$PY -u eval_speech.py lens/runs/roll-CLEAN-SHORTCONV-LR5E6B-100M/best.pt > lens/runs/short_conv_lr5e6b_gate.txt 2>&1
$PY -u eval_pool_stop.py lens/runs/roll-CLEAN-SHORTCONV-LR5E6B-100M/best.pt >> lens/runs/short_conv_lr5e6b_gate.txt 2>&1
echo "gate done"
