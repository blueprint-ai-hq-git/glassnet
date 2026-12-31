#!/bin/bash
# run_interpctrl2.sh - 2026-12-31: continue the interpolation control for 4x more steps.
#
# Why: interpctrl (4,000 steps) took the 48 withheld pairs from 0/10 to 4/10 (prediction was
# >= 8/10, missed). The arithmetic says why it is slow: 4000 steps x 0.45 chat x 0.80 short
# = ~1,440 short-row draws over ~6,467 short rows = ~0.22 visits per row, so the withheld
# pairs have been seen about a fifth of ONE time. This arm simply gives them ~4x more
# (16,000 steps -> ~0.9 visits per row) on the same pool, same lr, same seed.
# Same pool as interpctrl: data/poolINTERPCTRL/pool.jsonl (6,276 short + 191 withheld-pair rows
# + 29,096 mixed replay). Start: roll-INTERPCTRL-100M/final.pt (step 4000, interp 4/10).
# New run dir lens/runs/roll-INTERPCTRL2-100M; nothing overwritten. DIAGNOSTIC, not a gate.
# PRE-REGISTERED (lens/runs/INTERPCTRL2-PREDICTIONS.txt, written before the run):
#   P1 interp >= 8/10 at final.pt after 16,000 more steps (total 20,000)
#   P2 table20 >= 6/14 ; P3 probe exact >= 5/11 ; P4 speech stop >= 4/5 and loops <= 1/5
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

echo "=== INTERPCTRL2: from roll-INTERPCTRL-100M/final.pt, 16000 more steps, lr 1e-5 ==="
POOL_SEED=3 POOL_SIZE=100M POOL_STEPS=16000 POOL_LR=1e-5 \
POOL_SRC=lens/runs/roll-INTERPCTRL-100M/final.pt \
POOL_OUT=lens/runs/roll-INTERPCTRL2-100M \
  nice -n 19 ionice -c 3 $PY -u train_pool.py > lens/runs/interpctrl2_run.log 2>&1
echo "interpctrl2 train rc=$?"

# probe BOTH checkpoints (best.pt and final.pt) - best.pt is picked by val CE, not by interp
for CK in best final; do
  PROBE_ARITH_OUT=lens/runs/INTERPCTRL2-${CK^^}-ARITH.json \
    nice -n 19 ionice -c 3 $PY -u probe_arith2.py lens/runs/roll-INTERPCTRL2-100M/${CK}.pt 100M 16 > lens/runs/interpctrl2_${CK}_arith.txt 2>&1
  echo "interpctrl2 ${CK} arith rc=$?"
  nice -n 19 ionice -c 3 $PY -u eval_speech.py lens/runs/roll-INTERPCTRL2-100M/${CK}.pt > lens/runs/interpctrl2_${CK}_gate.txt 2>&1
  echo "interpctrl2 ${CK} speech rc=$?"
  nice -n 19 ionice -c 3 $PY -u probe_chat.py lens/runs/roll-INTERPCTRL2-100M/${CK}.pt 100M 48 > lens/runs/interpctrl2_${CK}_probe.txt 2>&1
  echo "interpctrl2 ${CK} probe rc=$?"
done
touch lens/runs/INTERPCTRL2-DONE
echo "OUTCOME: INTERPCTRL2_DONE"
