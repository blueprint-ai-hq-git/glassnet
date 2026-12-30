#!/bin/bash
# run_interpctrl.sh - 2026-12-30: interpolation LEARNABILITY CONTROL (diagnostic, not a gate).
# From the seed-3 wide-arm checkpoint (interp 0/10), fine-tune 4000 steps on the wide pool PLUS the
# 48 withheld pairs, then re-run the same arithmetic probe. See lens/runs/INTERPCTRL-PREDICTIONS.txt.
# New run dir lens/runs/roll-INTERPCTRL-100M; nothing overwritten or deleted.
set -uo pipefail
export PATH="/usr/local/bin:/usr/bin:/bin:$HOME/.local/bin"
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
PY=/home/yahya/hermes-env/bin/python
export OMP_NUM_THREADS=6 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export GLASSNET_TOPK=2048
export POOL_PATH=data/poolINTERPCTRL/pool.jsonl
export POOL_VAL_FROM=data/valBIG/val.jsonl
export POOL_EOS_W=1.0
export POOL_CHUNKS=4
export POOL_TRACK_W="chat:0.45,math:0.15,code:0.20,book:0.20"
export POOL_SHORT_P=0.8

echo "=== INTERP LEARNABILITY CONTROL: from roll-ANSCOV2-S3-100M/best.pt, 4000 steps, lr 1e-5, pooled+48 withheld pairs ==="
POOL_SEED=3 POOL_SIZE=100M POOL_STEPS=4000 POOL_LR=1e-5 \
POOL_SRC=lens/runs/roll-ANSCOV2-S3-100M/best.pt \
POOL_OUT=lens/runs/roll-INTERPCTRL-100M \
  nice -n 19 ionice -c 3 $PY -u train_pool.py > lens/runs/interpctrl_run.log 2>&1
echo "interpctrl train rc=$?"

PROBE_ARITH_OUT=lens/runs/INTERPCTRL-ARITH.json \
  nice -n 19 ionice -c 3 $PY -u probe_arith2.py lens/runs/roll-INTERPCTRL-100M/best.pt 100M 16 > lens/runs/interpctrl_arith.txt 2>&1
echo "interpctrl arith rc=$?"
nice -n 19 ionice -c 3 $PY -u eval_speech.py lens/runs/roll-INTERPCTRL-100M/best.pt > lens/runs/interpctrl_gate.txt 2>&1
echo "interpctrl speech rc=$?"
nice -n 19 ionice -c 3 $PY -u probe_chat.py lens/runs/roll-INTERPCTRL-100M/best.pt 100M 48 > lens/runs/interpctrl_probe.txt 2>&1
echo "interpctrl probe rc=$?"
touch lens/runs/INTERPCTRL-DONE
echo "OUTCOME: INTERPCTRL_DONE"
