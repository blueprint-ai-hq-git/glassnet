#!/bin/bash
# big_pool_chain.sh - 2026-12-27: the 15x-data arm.
# Why: every answer-quality problem so far (exact match 0/30, "2 + 2" -> "It is 24.") is
# the 100M model having seen only ~10M tokens (data/pool10M). Next to it a completely new
# licensed pool was built today from local data only: data/poolBIG/pool.jsonl
#  156.1M tokens / 290,961 rows  (chat 78.4M | math 33.0M | code 25.0M | book 25.0M)
#  sources: SlimOrca(MIT) ultrachat(MIT) OpenOrca(MIT) oasst2(Apache-2.0) hh-rlhf(MIT)
#           orca-math(MIT) metamathqa(MIT) openr1-math(Apache-2.0) OpenMathInstruct(CC-BY-4.0)
#           magicoder(MIT) apps(MIT) OpenCodeInstruct(CC-BY-4.0 verified today)
#           cosmopedia(Apache-2.0) gutenberg(MIT/PD)  -> all in DATA_LICENSES.md
# Speed: fp16 autocast was 4.6x SLOWER than fp32 on this GPU; sft_step now runs fp32
# (measured 4356 tok/s vs 949 tok/s, same loss/grad - bench_fp16_vs_fp32.py).
# Pre-registered (written BEFORE the run): read the 5-probe speech gate (stop_by_eos>=4/5,
# loops<=1/5) and 16-question probe_chat exact-answer count against the v5 baseline
# (roll-SHORTBASE-FIX-100M: stop 5/5, loops 0/5, 16-question probe 14/16 stop, exact answers
# 0/16). Any improvement in exact-answer count is the signal this arm is for; no clause redefined.
set -uo pipefail
export PATH="/usr/local/bin:/usr/bin:/bin:$HOME/.local/bin"
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
PY=/home/yahya/hermes-env/bin/python
export OMP_NUM_THREADS=6 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export POOL_PATH=data/poolBIG/pool.jsonl
# 2026-12-27: val must NOT be inside the training pool. check_val_overlap.py showed 6 of the
# original 16 held-out chat rows also sit in poolBIG -> data/valBIG/val.jsonl holds the 10
# clean ones (same rows, same order). Baseline CE is printed fresh at step 0 of this run.
export POOL_VAL_FROM=data/valBIG/val.jsonl
export POOL_EOS_W=1.0
export POOL_CHUNKS=4
export POOL_TRACK_W="chat:0.45,math:0.15,code:0.20,book:0.20"

echo "=== BIG POOL arm: 156M-token pool, 60000 steps, lr 3e-5, fp32 step ==="
POOL_SEED=1 POOL_SIZE=100M POOL_STEPS=60000 POOL_LR=3e-5 \
POOL_SRC=lens/runs/roll-SHORTBASE-FIX-100M/best.pt \
POOL_OUT=lens/runs/roll-BIG-100M \
  nice -n 19 ionice -c 3 $PY -u train_pool.py >> lens/runs/big_pool_sft.log 2>&1
# 2026-12-28: was `>` - a restart of this chain truncated the log twice (reboot 12-27 11:33, 12-28 07:50).
echo "big pool sft rc=$?"

nice -n 19 ionice -c 3 $PY -u eval_speech.py lens/runs/roll-BIG-100M/best.pt > lens/runs/big_pool_gate.txt 2>&1
echo "big pool gate rc=$?"
nice -n 19 ionice -c 3 $PY -u probe_chat.py lens/runs/roll-BIG-100M/best.pt 100M 48 > lens/runs/big_pool_probe.txt 2>&1
echo "big pool probe rc=$?"
tail -1 lens/runs/big_pool_gate.txt
tail -1 lens/runs/big_pool_probe.txt
