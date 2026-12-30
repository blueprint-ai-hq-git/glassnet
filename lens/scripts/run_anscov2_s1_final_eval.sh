#!/bin/bash
# run_anscov2_s1_final_eval.sh - 2026-12-30 18:20: EVAL-ONLY follow-up on wide seed 1.
#
# Why: the 3-seed wide-arm table (ANSCOV2-3SEED-SUMMARY.txt) read seed 1's arithmetic as
# seed-fragile (table20 1/14 vs 6/14, 7/14). But ANSCOV2-ARITH.json shows seed 1's gate ran on
# best.pt = step 5249 (best val CE 3.11898), while seed 2 ran at 17999 and seed 3 at 16499.
# Seed 1 trained the full 18000 steps (final.pt, 13:01). So the low table score may be a
# checkpoint-selection artefact rather than seed fragility.
#
# This script re-runs the SAME three gate evals (eval_speech.py, probe_chat.py 48, probe_arith2.py 16)
# on lens/runs/roll-ANSCOV2K2048-100M/final.pt, identical env (GLASSNET_TOPK=2048), writing to NEW
# files (nothing overwritten, no training, no gate redefinition). Then ancov2_s1_final_compare.py
# prints best vs final side by side.
set -uo pipefail
export PATH="/usr/local/bin:/usr/bin:/bin:$HOME/.local/bin"
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
PY=/home/yahya/hermes-env/bin/python
CK=lens/runs/roll-ANSCOV2K2048-100M/final.pt
export OMP_NUM_THREADS=6 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export GLASSNET_TOPK=2048

echo "=== EVAL-ONLY wide seed 1 final.pt (step 18000) vs best.pt (step 5249) ==="
nice -n 19 ionice -c 3 $PY -u eval_speech.py $CK > lens/runs/anscov2_s1final_gate.txt 2>&1
echo "s1final eval_speech rc=$?"
nice -n 19 ionice -c 3 $PY -u probe_chat.py $CK 100M 48 > lens/runs/anscov2_s1final_probe.txt 2>&1
echo "s1final probe rc=$?"
PROBE_ARITH_OUT=lens/runs/ANSCOV2-S1FINAL-ARITH.json \
  nice -n 19 ionice -c 3 $PY -u probe_arith2.py $CK 100M 16 > lens/runs/anscov2_s1final_arith.txt 2>&1
echo "s1final arith rc=$?"
$PY -u lens/scripts/anscov2_s1_final_compare.py > lens/runs/ANSCOV2-S1FINAL-COMPARE.txt 2>&1
echo "s1final compare rc=$?"
tail -8 lens/runs/ANSCOV2-S1FINAL-COMPARE.txt
echo "OUTCOME: ANSCOV2-S1FINAL-DONE"
date
