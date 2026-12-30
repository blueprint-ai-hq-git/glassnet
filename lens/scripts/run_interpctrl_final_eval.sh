#!/bin/bash
# run_interpctrl_final_eval.sh - 2026-12-30 21:20: EVAL-ONLY follow-up on the INTERPCTRL control.
# Why: train_pool.py saves best.pt on val chat CE; during interpctrl val CE never beat the
# step-249 value 3.1172, so run_interpctrl.sh's probes score best.pt = step 249, not the
# 4000-step model (final.pt, 21:17). The learnability question is about the trained model,
# so this re-runs the SAME three evals on final.pt (GLASSNET_TOPK=2048), new files only.
# Original gate/control files are untouched; nothing redefined.
set -uo pipefail
export PATH="/usr/local/bin:/usr/bin:/bin:$HOME/.local/bin"
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
PY=/home/yahya/hermes-env/bin/python
CK=lens/runs/roll-INTERPCTRL-100M/final.pt
export OMP_NUM_THREADS=6 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export GLASSNET_TOPK=2048

echo "=== EVAL-ONLY INTERPCTRL final.pt (step 4000) vs best.pt (step 249) ==="
nice -n 19 ionice -c 3 $PY -u eval_speech.py $CK > lens/runs/interpctrl_final_gate.txt 2>&1
echo "interpctrl final eval_speech rc=$?"
nice -n 19 ionice -c 3 $PY -u probe_chat.py $CK 100M 48 > lens/runs/interpctrl_final_probe.txt 2>&1
echo "interpctrl final probe rc=$?"
PROBE_ARITH_OUT=lens/runs/INTERPCTRL-FINAL-ARITH.json \
  nice -n 19 ionice -c 3 $PY -u probe_arith2.py $CK 100M 16 > lens/runs/interpctrl_final_arith.txt 2>&1
echo "interpctrl final arith rc=$?"
if [ -f lens/runs/interpctrl_gate.txt ] && [ -f lens/runs/INTERPCTRL-ARITH.json ]; then
  $PY -u lens/scripts/anscov2_final_compare.py \
    "INTERPCTRL" \
    "  best  (step 249)|lens/runs/interpctrl_gate.txt|lens/runs/interpctrl_probe.txt|lens/runs/INTERPCTRL-ARITH.json" \
    "final (step 4000)|lens/runs/interpctrl_final_gate.txt|lens/runs/interpctrl_final_probe.txt|lens/runs/INTERPCTRL-FINAL-ARITH.json" \
    > lens/runs/INTERPCTRL-FINAL-COMPARE.txt 2>&1
  echo "interpctrl final compare rc=$?"
  tail -10 lens/runs/INTERPCTRL-FINAL-COMPARE.txt
fi
echo "OUTCOME: INTERPCTRL-FINAL-DONE"
date
