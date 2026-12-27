#!/bin/bash
# shortbase_oversample_chain.sh - 2026-12-27: base-pool arm v6, the next lever named in
# docs/history/SHORT-STOP-LADDER.md: v5 halved answer CE (4.0871 -> 2.1527) but
# POOL_SHORT_P was 0.00, so a 3000-step run visited each of the 1555 short-direct rows ~0.14
# times and exact match stayed 0/30. Same fixed-path recipe as v5, ONLY changes: POOL_SHORT_P
# 0.00 -> 0.80 (the draw-probability knob already in train_pool.py) and POOL_STEPS 3000 ->
# 12000 (~2.9 expected visits per short row).
# PRE-REGISTERED GATE (written before the run):
#   stop_by_eos >= 4/5 AND loops <= 1/5 AND best held-out chat CE <= 3.3653
#   AND selfcheck exact_answer_match >= 6/30 (v5: 0/30)
#   AND answer CE on those 30 rows (measure_short_rows_ce.py) <= 1.50 (v5: 2.1527)
# Any failed clause = that axis recorded as FAILED, no redefinition.
set -uo pipefail
export PATH="/usr/local/bin:/usr/bin:/bin:$HOME/.local/bin"
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
PY=/home/yahya/hermes-env/bin/python
export OMP_NUM_THREADS=6 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export POOL_PATH=data/pool10M_shortbase/pool.jsonl
export POOL_VAL_FROM=data/pool10M/pool.jsonl
export POOL_EOS_W=1.0
export POOL_SHORT_P=0.8

echo "=== shortbase oversample arm v6: v1 pool, fixed 2-D bank path, POOL_SHORT_P 0.8, 12000 steps, lr 1e-5 ==="
POOL_SEED=1 POOL_SIZE=100M POOL_STEPS=12000 POOL_LR=1e-5 \
POOL_SRC=lens/runs/roll-CLEAN-CHAT-100M/best.pt \
POOL_OUT=lens/runs/roll-SHORTBASE-OVS-100M \
  nice -n 19 ionice -c 3 $PY -u train_pool.py > lens/runs/shortbase_ovs_sft.log 2>&1
echo "shortbase ovs sft rc=$?"
nice -n 19 ionice -c 3 $PY -u eval_speech.py lens/runs/roll-SHORTBASE-OVS-100M/best.pt > lens/runs/shortbase_ovs_gate.txt 2>&1
echo "shortbase ovs gate rc=$?"
nice -n 19 ionice -c 3 $PY -u eval_short_train.py lens/runs/roll-SHORTBASE-OVS-100M/best.pt 30 > lens/runs/shortbase_ovs_selfcheck.txt 2>&1
echo "shortbase ovs selfcheck rc=$?"
nice -n 19 ionice -c 3 $PY -u lens/scripts/measure_short_rows_ce.py lens/runs/roll-SHORTBASE-OVS-100M/best.pt > lens/runs/shortbase_ovs_shortrows_ce.txt 2>&1
echo "shortbase ovs shortrows ce rc=$?"
nice -n 19 ionice -c 3 $PY -u lens/scripts/short_ladder_gate.py lens/runs/shortbase_ovs_gate.txt lens/runs/shortbase_ovs_sft.log 3.3653 > lens/runs/shortbase_ovs_verdict.txt 2>&1 || true
cat lens/runs/shortbase_ovs_verdict.txt
tail -1 lens/runs/shortbase_ovs_gate.txt
tail -1 lens/runs/shortbase_ovs_selfcheck.txt
cat lens/runs/shortbase_ovs_shortrows_ce.txt
