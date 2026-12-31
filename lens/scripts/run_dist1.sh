#!/bin/bash
# run_dist1.sh - 2026-12-31: DIST1, the fact-coverage arm.
# Pool: data/poolDIST/pool.jsonl = data/poolINTERPCTRL/pool.jsonl (35,563 rows, byte-identical
# to what interpctrl2 trained on) + 1,438 new curated short-fact rows (build_fact_pool.py).
# Start: roll-INTERPCTRL2-100M/final.pt (the best-answering checkpoint: probe 9/11, table20
# 12/14, interp 5/10, speech 5/5, CE 3.2363). 16,000 steps, lr 1e-5, seed 3.
# Bets: lens/runs/DIST1-PREDICTIONS.txt (written before the run).
set -uo pipefail
export PATH="/usr/local/bin:/usr/bin:/bin:$HOME/.local/bin"
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
PY=/home/yahya/hermes-env/bin/python
export OMP_NUM_THREADS=6 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export GLASSNET_TOPK=2048
export POOL_PATH=data/poolDIST/pool.jsonl
export POOL_VAL_FROM=data/valBIG/val.jsonl
export POOL_EOS_W=1.0
export POOL_CHUNKS=4
export POOL_TRACK_W="chat:0.45,math:0.15,code:0.20,book:0.20"
export POOL_SHORT_P=0.8

echo "=== DIST1: from roll-INTERPCTRL2-100M/final.pt, poolDIST (37,001 rows), 16000 steps, lr 1e-5 ==="
POOL_SEED=3 POOL_SIZE=100M POOL_STEPS=16000 POOL_LR=1e-5 \
POOL_SRC=lens/runs/roll-INTERPCTRL2-100M/final.pt \
POOL_OUT=lens/runs/roll-DIST1-100M \
  nice -n 19 ionice -c 3 $PY -u train_pool.py > lens/runs/dist1_run.log 2>&1
echo "dist1 train rc=$?"

for CK in best final; do
  PROBE_ARITH_OUT=lens/runs/DIST1-${CK^^}-ARITH.json \
    nice -n 19 ionice -c 3 $PY -u probe_arith2.py lens/runs/roll-DIST1-100M/${CK}.pt 100M 16 > lens/runs/dist1_${CK}_arith.txt 2>&1
  echo "dist1 ${CK} arith rc=$?"
  nice -n 19 ionice -c 3 $PY -u eval_speech.py lens/runs/roll-DIST1-100M/${CK}.pt > lens/runs/dist1_${CK}_gate.txt 2>&1
  echo "dist1 ${CK} speech rc=$?"
  nice -n 19 ionice -c 3 $PY -u probe_chat.py lens/runs/roll-DIST1-100M/${CK}.pt 100M 48 > lens/runs/dist1_${CK}_probe.txt 2>&1
  echo "dist1 ${CK} probe rc=$?"
done
touch lens/runs/DIST1-DONE
echo "OUTCOME: DIST1_DONE"
