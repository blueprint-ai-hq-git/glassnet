#!/bin/bash
# run_k2048_probes.sh - 2026-12-29: the MISSING CELLS for the k=2048 arm.
#
# roll-K2048-100M/best.pt (k=2048 GlassLayer, GLASSNET_TOPK=2048, dense_day_sft 12000 steps,
# held-out chat CE 3.49369 vs k=1024 4.12109 - K2048-VERDICT.json) was only judged on CE + speech.
# It was NEVER run on the two short-answer instruments the answer-coverage arm passed:
#   probe_chat.py  (16 short questions, exact count)  -> lens/runs/K2048-PROBE.txt
#   probe_arith.py (13..20 held out + 1..12 table)    -> lens/runs/K2048-ARITH.json
# Those evals decide whether k=2048 alone already carries short-answer skill, which is the
# measurement the k=2048 + answer-coverage combination question depends on.
# READ-ONLY on weights: no training, no file overwritten (PROBE_ARITH_OUT keeps ANSCOV-ARITH.json
# intact). GPU needed only for inference (~minutes). No new gate.
set -uo pipefail
export PATH="/usr/local/bin:/usr/bin:/bin:$HOME/.local/bin"
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
PY=/home/yahya/hermes-env/bin/python
export OMP_NUM_THREADS=6 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export GLASSNET_TOPK=2048   # same cap the arm was trained with
CK=lens/runs/roll-K2048-100M/best.pt

echo "=== k=2048 arm: probe_chat (16 Qs) + probe_arith (table 14 / heldout 10) on $CK ==="
nice -n 19 ionice -c 3 $PY -u probe_chat.py $CK 100M 48 > lens/runs/K2048-PROBE.txt 2>&1
echo "k2048 probe_chat rc=$?"
PROBE_ARITH_OUT=lens/runs/K2048-ARITH.json \
  nice -n 19 ionice -c 3 $PY -u probe_arith.py $CK 100M 16 > lens/runs/K2048-ARITH.txt 2>&1
echo "k2048 probe_arith rc=$?"
tail -2 lens/runs/K2048-PROBE.txt
tail -2 lens/runs/K2048-ARITH.txt
echo "OUTCOME: K2048PROBES_DONE"
