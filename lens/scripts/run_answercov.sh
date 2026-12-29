#!/bin/bash
# run_answercov.sh - 2026-12-29: the ANSWER-COVERAGE arm (data fix for the 0/16 exact answers).
#
# Diagnosis (docs/CHAT-ABILITY-DATA-HOLE.md, 2026-12-28): only 9/16 probe questions exist as
# <user>/<assistant> turns in poolBIG, ZERO rows for 2+2, 7+8, 12x12, boiling point, bees; the
# 1,555 short-direct rows were drawn ~0.15x each in a 45k-step arm (POOL_SHORT_P 0.00); and on
# arithmetic the arm WAS trained on it scored 0/20 exact.
# Fix (both in ONE arm, same recipe as big_pool2 otherwise):
#   1. poolBIG got +2,875 short-direct rows (build_answer_cov.py: addition table 1..12,
#      multiplication table 1..12, subtraction, square roots, the missing facts) -> 4,430 total;
#   2. POOL_SHORT_P 0.00 -> 0.80 (chat steps draw a short-direct row 80% of the time):
#      18000 steps x 0.45 chat x 0.80 = ~6,480 draws over 4,430 rows = ~1.5 visits per row.
# Start: roll-BIG2-100M/best.pt (best held-out chat CE 3.1481, probe 0/16, speech 5/5).
#
# PRE-REGISTERED GATE (lens/runs/ANSCOV-PREDICTIONS.txt, written before the run):
#   A) speech: stop_by_eos >= 4/5 AND loops <= 1/5
#   B) probe exact >= 5 of the 11 checkable questions (now 0/11)
#   C) held-out arithmetic (numbers 13..20, NOT in the table) exact >= 2/10
#   PASS only if A, B and C all hold.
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
export POOL_SHORT_P=0.8

echo "=== ANSWER-COVERAGE arm: from roll-BIG2-100M/best.pt, 18000 steps, lr 1e-5, POOL_SHORT_P 0.8 ==="
POOL_SEED=1 POOL_SIZE=100M POOL_STEPS=18000 POOL_LR=1e-5 \
POOL_SRC=lens/runs/roll-BIG2-100M/best.pt \
POOL_OUT=lens/runs/roll-ANSCOV-100M \
  nice -n 19 ionice -c 3 $PY -u train_pool.py > lens/runs/answercov_sft.log 2>&1
echo "answercov sft rc=$?"

nice -n 19 ionice -c 3 $PY -u eval_speech.py lens/runs/roll-ANSCOV-100M/best.pt > lens/runs/answercov_gate.txt 2>&1
echo "answercov eval_speech rc=$?"
nice -n 19 ionice -c 3 $PY -u probe_chat.py lens/runs/roll-ANSCOV-100M/best.pt 100M 48 > lens/runs/answercov_probe.txt 2>&1
echo "answercov probe rc=$?"
nice -n 19 ionice -c 3 $PY -u probe_arith.py lens/runs/roll-ANSCOV-100M/best.pt 100M 16 > lens/runs/answercov_arith.txt 2>&1
echo "answercov arith rc=$?"
$PY -u lens/scripts/answercov_gate.py > lens/runs/ANSCOV-VERDICT.txt 2>&1
echo "answercov verdict rc=$?"
tail -3 lens/runs/ANSCOV-VERDICT.txt
echo "OUTCOME: ANSCOV_DONE"
