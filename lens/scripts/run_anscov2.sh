#!/bin/bash
# run_anscov2.sh - 2026-12-30: WIDE (1..20) answer-coverage arm with an interpolation split.
#
# Why: seed 1 answered the trained 1..12 table (11/14) but the unseen range 13..20 was 3/10,
# seed 2 0/10 (it recited table numbers). build_answer_cov2.py widened the trained table to 1..20
# (+1,846 short-direct rows -> 6,276 total) and WITHHELD 10% of the pairs touching 13..20
# (24 add + 24 mul, lens/runs/ANSWER-COV2-HELDOUT.json), so the next arm is tested on pairs
# INSIDE the trained range that it never saw (interpolation), not only on a never-seen range.
# Recipe = the combined arm that passed on seed 1 (run_anscovk2048.sh): GLASSNET_TOPK=2048,
# from roll-BIG2-100M/best.pt, 18000 steps, lr 1e-5, POOL_SHORT_P 0.8, seed 1, CHUNKS 4, EOS_W 1.0,
# track weights unchanged. New run dir roll-ANSCOV2K2048-100M (nothing overwritten).
#
# PRE-REGISTERED GATE (lens/runs/ANSCOV2-PREDICTIONS.txt, written before the run):
#   A) speech: stop_by_eos >= 4/5 AND loops <= 1/5
#   B) probe exact >= 5 of the 11 checkable questions
#   C) INTERPOLATION arithmetic (withheld pairs, inside 1..20) exact >= 2/10
#   D) not a clause, reported: table20 (13..20) and extrapolation (21..30) counts
set -uo pipefail
export PATH="/usr/local/bin:/usr/bin:/bin:$HOME/.local/bin"
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
PY=/home/yahya/hermes-env/bin/python
export OMP_NUM_THREADS=6 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export GLASSNET_TOPK=2048
export POOL_PATH=data/poolBIG/pool.jsonl
export POOL_VAL_FROM=data/valBIG/val.jsonl
export POOL_EOS_W=1.0
export POOL_CHUNKS=4
export POOL_TRACK_W="chat:0.45,math:0.15,code:0.20,book:0.20"
export POOL_SHORT_P=0.8

echo "=== WIDE (1..20) answer-coverage arm: from roll-BIG2-100M/best.pt, 18000 steps, lr 1e-5, POOL_SHORT_P 0.8, GLASSNET_TOPK 2048 ==="
POOL_SEED=1 POOL_SIZE=100M POOL_STEPS=18000 POOL_LR=1e-5 \
POOL_SRC=lens/runs/roll-BIG2-100M/best.pt \
POOL_OUT=lens/runs/roll-ANSCOV2K2048-100M \
  nice -n 19 ionice -c 3 $PY -u train_pool.py > lens/runs/anscov2_sft.log 2>&1
echo "anscov2 sft rc=$?"

nice -n 19 ionice -c 3 $PY -u eval_speech.py lens/runs/roll-ANSCOV2K2048-100M/best.pt > lens/runs/anscov2_gate.txt 2>&1
echo "anscov2 eval_speech rc=$?"
nice -n 19 ionice -c 3 $PY -u probe_chat.py lens/runs/roll-ANSCOV2K2048-100M/best.pt 100M 48 > lens/runs/anscov2_probe.txt 2>&1
echo "anscov2 probe rc=$?"
PROBE_ARITH_OUT=lens/runs/ANSCOV2-ARITH.json \
  nice -n 19 ionice -c 3 $PY -u probe_arith2.py lens/runs/roll-ANSCOV2K2048-100M/best.pt 100M 16 > lens/runs/anscov2_arith.txt 2>&1
echo "anscov2 arith rc=$?"
$PY -u lens/scripts/anscov2_gate.py > lens/runs/ANSCOV2-VERDICT.txt 2>&1
echo "anscov2 verdict rc=$?"
tail -4 lens/runs/ANSCOV2-VERDICT.txt
echo "OUTCOME: ANSCOV2_DONE"
