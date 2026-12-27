#!/bin/bash
# big_pool2_chain.sh - 2026-12-27 13:3x: continuation of the 15x-data arm, pre-registered BEFORE launch.
# Why: the BIG arm (roll-BIG-100M, 60000 steps) has seen only ~31M tokens (0.2 epochs of the
# 156.1M-token pool) for a 100M-parameter model, and its val CE is FLAT (3.3506 mean over 45 VAL
# points, OLS slope +0.00135/1000 steps, t=1.70). So the lever here is simply more steps on the
# same pool; no other knob changes.
# (Premise corrected 14:35 - see CORRECTION below; the gate clauses are unchanged.)
# CORRECTION 2026-12-27 14:35 (premise only, gate clauses UNCHANGED): the "val CE is FLAT" premise
# below was early-sample noise. Re-measured on 86 VAL lines to step 33749: slope -0.003704/1000
# steps, t=-8.653 overall; flat over the last 3750 steps (slope -0.001034, t=-0.254); best 3.2635
# still unbeaten. See docs/history/BIGPOOL-2026-12-27.md sections 6-7 and lens/runs/BIG-VAL-TREND.json.
# Recipe identical to big_pool_chain.sh (poolBIG, valBIG, POOL_CHUNKS=4, same track weights, lr 3e-5,
# seed 1, POOL_EOS_W=1.0); ONLY changed: POOL_SRC = roll-BIG-100M/latest.pt (best.pt is the step-249
# weights because the arm plateaued, latest.pt is the current ~step-26350-+-tail state), POOL_OUT = roll-BIG2-100M,
# POOL_STEPS = 60000 -> 90000 (~12.5 h at the BIG arm's measured 0.5046 s/step).
# PRE-REGISTERED GATE (all clauses; a failed clause is recorded as FAILED, no redefinition):
#   stop_by_eos >= 4/5 AND loops <= 1/5                                    (eval_speech.py, 5 probes)
#   best held-out chat CE on data/valBIG/val.jsonl STRICTLY LOWER than the best CE the BIG arm
#     itself recorded in its own VAL lines (grep 'VAL step' lens/runs/big_pool_sft.log; known so
#     far: best 3.2635 @ step 249, step-0 baseline 3.2256)
#   probe_chat.py 16-question exact-answer count > 0/16                    (v5 baseline: 0/16)
set -uo pipefail
export PATH="/usr/local/bin:/usr/bin:/bin:$HOME/.local/bin"
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
PY=/home/yahya/hermes-env/bin/python
export OMP_NUM_THREADS=6 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export POOL_PATH=data/poolBIG/pool.jsonl
export POOL_VAL_FROM=data/valBIG/val.jsonl
export POOL_EOS_W=1.0
export POOL_CHUNKS=4
export POOL_TRACK_W="chat:0.45,math:0.15,code:0.20,book:0.20"

echo "=== BIG POOL arm 2 (continuation): from roll-BIG-100M/latest.pt, 90000 steps, lr 3e-5, fp32 step ==="
POOL_SEED=1 POOL_SIZE=100M POOL_STEPS=90000 POOL_LR=3e-5 \
POOL_SRC=lens/runs/roll-BIG-100M/latest.pt \
POOL_OUT=lens/runs/roll-BIG2-100M \
  nice -n 19 ionice -c 3 $PY -u train_pool.py > lens/runs/big_pool2_sft.log 2>&1
echo "big pool 2 sft rc=$?"

nice -n 19 ionice -c 3 $PY -u eval_speech.py lens/runs/roll-BIG2-100M/best.pt > lens/runs/big_pool2_gate.txt 2>&1
echo "big pool 2 gate rc=$?"
nice -n 19 ionice -c 3 $PY -u probe_chat.py lens/runs/roll-BIG2-100M/best.pt 100M 48 > lens/runs/big_pool2_probe.txt 2>&1
echo "big pool 2 probe rc=$?"
tail -1 lens/runs/big_pool2_gate.txt
tail -1 lens/runs/big_pool2_probe.txt
# binary pre-registered verdict -> lens/runs/BIGPOOL2-GATE.json (clauses A, B, C)
$PY -u lens/scripts/gate_bigpool2.py > lens/runs/big_pool2_verdict.txt 2>&1
echo "big pool 2 verdict rc=$?"
