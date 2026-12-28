#!/bin/bash
# run_twin.sh - 2026-12-28: the PLAIN CONTROL TWIN for the chat line (stage 1 only).
#
# Why: "the same capability as a regular model of the same size" is measured for the image and
# small text models, never for the 100M chat line. This is the matched black-box control:
# dense_day_sft.py (the exact stage-1 script that made roll-CLEAN-100M) with ONE change -
# GLASSNET_PLAIN_FFN=1 swaps GlassLayer -> PlainFFN (GELU, dense, same shapes; 100,357,632 vs
# 100,357,640 params = 8 scalars apart). Same data, same rng seed (29), same steps (12000),
# same LR (1e-4), fresh init (both: no pretrained base for 100M).
#
# PRE-REGISTERED GATE (binary, pre-written in lens/runs/TWIN-PREDICTIONS.txt):
#   glass reference = roll-CLEAN-100M/speak_meta.json  best_val 4.12109 (step 11749), base 8.7774
#   PARITY       |twin_best - glass_best| <= 0.05
#   GLASS WORSE  twin_best <  glass_best - 0.05
#   GLASS BETTER twin_best >  glass_best + 0.05
#   plus: eval_speech + probe_chat on the twin's best.pt, printed, no gate clause.
set -uo pipefail
export PATH="/usr/local/bin:/usr/bin:/bin:$HOME/.local/bin"
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
PY=/home/yahya/hermes-env/bin/python
export OMP_NUM_THREADS=6 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export GLASSNET_PLAIN_FFN=1          # <- the ONLY difference from clean_chain.sh stage 1

echo "=== PLAIN TWIN stage 1: dense_day_sft 12000 steps, lr 1e-4, fresh init, PlainFFN ==="
SPEAK_SIZE=100M SPEAK_STEPS=12000 SPEAK_LR=1e-4 SPEAK_OUT=lens/runs/roll-TWIN-100M \
  nice -n 19 ionice -c 3 $PY -u dense_day_sft.py >> lens/runs/twin_sft.log 2>&1
echo "twin sft rc=$?"

nice -n 19 ionice -c 3 $PY -u eval_speech.py lens/runs/roll-TWIN-100M/best.pt > lens/runs/twin_gate.txt 2>&1
echo "twin eval_speech rc=$?"
nice -n 19 ionice -c 3 $PY -u probe_chat.py lens/runs/roll-TWIN-100M/best.pt 100M 48 > lens/runs/twin_probe.txt 2>&1
echo "twin probe rc=$?"
$PY -u lens/scripts/twin_verdict.py > lens/runs/TWIN-VERDICT.txt 2>&1
echo "twin verdict rc=$?"
tail -2 lens/runs/TWIN-VERDICT.txt
echo "OUTCOME: TWIN_DONE"
