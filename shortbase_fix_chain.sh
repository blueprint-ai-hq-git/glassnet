#!/bin/bash
# shortbase_fix_chain.sh - 2026-12-26: base-pool fix v5. Identical recipe to v1 (shortbase_chain.sh)
# but the 2-D latent-bank reshape bug in glassnet_ctx.py is fixed, so the trainer's global attention
# is the one eval_speech.py actually generates with (see docs/history/SHORT-STOP-LADDER.md ROOT CAUSE).
# PRE-REGISTERED GATE (written before the run): stop_by_eos >= 4/5 AND loops <= 1/5 AND
# held-out chat CE (fixed path, base 3.2653) <= 3.3653.
set -uo pipefail
export PATH="/usr/local/bin:/usr/bin:/bin:$HOME/.local/bin"
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
PY=/home/yahya/hermes-env/bin/python
export OMP_NUM_THREADS=6 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export POOL_PATH=data/pool10M_shortbase/pool.jsonl
export POOL_VAL_FROM=data/pool10M/pool.jsonl
export POOL_EOS_W=1.0

echo "=== shortbase fix arm: v1 pool, fixed 2-D bank path, 3000 steps, lr 1e-5 ==="
POOL_SEED=1 POOL_SIZE=100M POOL_STEPS=3000 POOL_LR=1e-5 \
POOL_SRC=lens/runs/roll-CLEAN-CHAT-100M/best.pt \
POOL_OUT=lens/runs/roll-SHORTBASE-FIX-100M \
  nice -n 19 ionice -c 3 $PY -u train_pool.py > lens/runs/shortbase_fix_sft.log 2>&1
echo "shortbase fix sft rc=$?"
nice -n 19 ionice -c 3 $PY -u eval_speech.py lens/runs/roll-SHORTBASE-FIX-100M/best.pt > lens/runs/shortbase_fix_gate.txt 2>&1
echo "shortbase fix gate rc=$?"
nice -n 19 ionice -c 3 $PY -u eval_short_train.py lens/runs/roll-SHORTBASE-FIX-100M/best.pt 30 > lens/runs/shortbase_fix_selfcheck.txt 2>&1
echo "shortbase fix selfcheck rc=$?"
nice -n 19 ionice -c 3 $PY -u lens/scripts/short_ladder_gate.py lens/runs/shortbase_fix_gate.txt lens/runs/shortbase_fix_sft.log 3.3653 > lens/runs/shortbase_fix_verdict.txt 2>&1 || true
cat lens/runs/shortbase_fix_verdict.txt
tail -1 lens/runs/shortbase_fix_gate.txt
tail -1 lens/runs/shortbase_fix_selfcheck.txt
