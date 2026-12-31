#!/bin/bash
# run_dist2.sh - 2026-12-31: DIST2 = 8,000 more low-lr steps on the same poolDIST, from
# roll-DIST1-100M/final.pt. Bets: lens/runs/DIST2-PREDICTIONS.txt (written before the run).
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

echo "=== DIST2: from roll-DIST1-100M/final.pt, 8000 steps, lr 5e-6 ==="
POOL_SEED=4 POOL_SIZE=100M POOL_STEPS=8000 POOL_LR=5e-6 \
POOL_SRC=lens/runs/roll-DIST1-100M/final.pt \
POOL_OUT=lens/runs/roll-DIST2-100M \
  nice -n 19 ionice -c 3 $PY -u train_pool.py > lens/runs/dist2_run.log 2>&1
echo "dist2 train rc=$?"

for CK in best final; do
  PROBE_ARITH_OUT=lens/runs/DIST2-${CK^^}-ARITH.json \
    nice -n 19 ionice -c 3 $PY -u probe_arith2.py lens/runs/roll-DIST2-100M/${CK}.pt 100M 16 > lens/runs/dist2_${CK}_arith.txt 2>&1
  echo "dist2 ${CK} arith rc=$?"
  nice -n 19 ionice -c 3 $PY -u eval_speech.py lens/runs/roll-DIST2-100M/${CK}.pt > lens/runs/dist2_${CK}_gate.txt 2>&1
  echo "dist2 ${CK} speech rc=$?"
  nice -n 19 ionice -c 3 $PY -u probe_chat.py lens/runs/roll-DIST2-100M/${CK}.pt 100M 48 > lens/runs/dist2_${CK}_probe.txt 2>&1
  echo "dist2 ${CK} probe rc=$?"
done
touch lens/runs/DIST2-DONE
echo "OUTCOME: DIST2_DONE"
