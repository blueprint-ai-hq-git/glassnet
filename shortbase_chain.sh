#!/bin/bash
# shortbase_chain.sh - 2026-12-26: first arm that fixes the BASE pool instead of fine-tuning on a short pool.
# Why: docs/history/SHORT-STOP-LADDER.md. The base CLEAN-CHAT-100M stops 0/5 on the gate probes and
# pool_answer_stats.py showed its training pool (data/pool10M/pool.jsonl, 13,546 rows) has only 2.8%
# answers that are short AND end <eos> (median answer 227 tokens). Three seeded short-conv arms on top
# of that base failed the gate (0 of 3 seeds, stop 1-2/5).
# What: data/pool10M_shortbase/pool.jsonl = base pool byte-for-byte + 1,555 fresh short direct-answer rows
# (build_shortbase_pool.py; 11.79% of assistant rows; answers median 4 tok, p90 16, max 23, all end <eos>;
# none of the 5 gate probes, printed as gate_probes_present [] in lens/runs/shortbase_pool_build.txt).
# Arm: continue from the SAME base checkpoint lens/runs/roll-CLEAN-CHAT-100M/best.pt for 3000 steps,
# lr 1e-5, no extra EOS weight (POOL_EOS_W=1; the pool itself now teaches stopping), POOL_SEED=1.
# POOL_VAL_FROM=data/pool10M/pool.jsonl keeps the held-out val IDENTICAL to the base run (16 last chat rows).
# PRE-REGISTERED GATE (before the run): stop_by_eos >= 4/5 AND loops <= 1/5 on eval_speech.py's 5 probes,
# AND held-out chat CE <= 2.3775 (base best_val 2.2775 + 0.10). Anything else = FAIL.
set -uo pipefail
export PATH="/usr/local/bin:/usr/bin:/bin:$HOME/.local/bin"
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
PY=/home/yahya/hermes-env/bin/python
export OMP_NUM_THREADS=6 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export POOL_PATH=data/pool10M_shortbase/pool.jsonl
export POOL_VAL_FROM=data/pool10M/pool.jsonl
export POOL_EOS_W=1.0

echo "=== shortbase arm: base pool + 1555 short-direct rows, 3000 steps, lr 1e-5 ==="
POOL_SEED=1 POOL_SIZE=100M POOL_STEPS=3000 POOL_LR=1e-5 \
POOL_SRC=lens/runs/roll-CLEAN-CHAT-100M/best.pt \
POOL_OUT=lens/runs/roll-SHORTBASE-100M \
  nice -n 19 ionice -c 3 $PY -u train_pool.py > lens/runs/shortbase_sft.log 2>&1
echo "shortbase sft rc=$?"
nice -n 19 ionice -c 3 $PY -u eval_speech.py lens/runs/roll-SHORTBASE-100M/best.pt > lens/runs/shortbase_gate.txt 2>&1
echo "shortbase gate rc=$?"
tail -1 lens/runs/shortbase_gate.txt
