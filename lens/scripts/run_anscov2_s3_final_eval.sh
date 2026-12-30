#!/bin/bash
# run_anscov2_s3_final_eval.sh - 2026-12-30 18:50: EVAL-ONLY follow-up on wide seed 3.
# Why: the 3-seed wide-arm table (ANSCOV2-3SEED-SUMMARY.txt) scored seed 3 on best.pt = step 16499
# (chosen by val CE) while training ran to step 18000 (final.pt written 17:40). Seed 2 was scored at
# 17999 vs final 18000 (1 step, no gap); seed 1's same confound was checked 18:20 (ANSCOV2-S1FINAL-
# COMPARE.txt: final.pt moved table20 1/14 -> 8/14, probe 1/11 -> 5/11, interp 0/10 -> 1/10).
# This re-runs the SAME three gate evals (eval_speech.py, probe_chat.py 48, probe_arith2.py 16) on
# lens/runs/roll-ANSCOV2-S3-100M/final.pt, identical env (GLASSNET_TOPK=2048), writing to NEW files
# (nothing overwritten, no training, gate NOT redefined: gate stays scored on best.pt).
set -uo pipefail
export PATH="/usr/local/bin:/usr/bin:/bin:$HOME/.local/bin"
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
PY=/home/yahya/hermes-env/bin/python
CK=lens/runs/roll-ANSCOV2-S3-100M/final.pt
export OMP_NUM_THREADS=6 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export GLASSNET_TOPK=2048

echo "=== EVAL-ONLY wide seed 3 final.pt (step 18000) vs best.pt (step 16499) ==="
nice -n 19 ionice -c 3 $PY -u eval_speech.py $CK > lens/runs/anscov2_s3final_gate.txt 2>&1
echo "s3final eval_speech rc=$?"
nice -n 19 ionice -c 3 $PY -u probe_chat.py $CK 100M 48 > lens/runs/anscov2_s3final_probe.txt 2>&1
echo "s3final probe rc=$?"
PROBE_ARITH_OUT=lens/runs/ANSCOV2-S3FINAL-ARITH.json \
  nice -n 19 ionice -c 3 $PY -u probe_arith2.py $CK 100M 16 > lens/runs/anscov2_s3final_arith.txt 2>&1
echo "s3final arith rc=$?"
$PY -u lens/scripts/anscov2_final_compare.py \
  "WIDE SEED 3" \
  "  best  (step 16499)|lens/runs/anscov2_s3_gate.txt|lens/runs/anscov2_s3_probe.txt|lens/runs/ANSCOV2-S3-ARITH.json" \
  "final (step 18000)|lens/runs/anscov2_s3final_gate.txt|lens/runs/anscov2_s3final_probe.txt|lens/runs/ANSCOV2-S3FINAL-ARITH.json" \
  > lens/runs/ANSCOV2-S3FINAL-COMPARE.txt 2>&1
echo "s3final compare rc=$?"
tail -8 lens/runs/ANSCOV2-S3FINAL-COMPARE.txt
echo "OUTCOME: ANSCOV2-S3FINAL-DONE"
date
