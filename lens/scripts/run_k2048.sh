#!/bin/bash
# run_k2048.sh - 2026-12-29: does raising the GlassLayer top-k cap remove the 0.54 CE cost?
#
# Measured yesterday: GlassLayer (k=1024) 4.12109 vs PlainFFN twin 3.58075 at the same budget
# and the same shapes (100,357,640 params both). Cause: the glass layer gives each token 2.61x
# fewer effective features (PR 475.5 vs 1242.9) because of the per-token top-k=1024 cap.
#   Widening k at INFERENCE does not work: k=1024 CE 3.9888 / k=2048 4.6250 / dense 8.2017
#   (lens/runs/TWIN-K-SWEEP.json); rescaling u recovers only 0.153 of the 0.636 lost.
# So this is a RETRAIN with k=2048 (GLASSNET_TOPK=2048 - no extra params, same recipe as
# roll-CLEAN-100M stage 1: dense_day_sft, 12000 steps, lr 1e-4, fresh init, 100M shape).
#
# PRE-REGISTERED GATE (lens/runs/K2048-PREDICTIONS.txt, written before the run):
#   glass k=1024 = 4.12109 (roll-CLEAN-100M)   twin PlainFFN = 3.58075 (roll-TWIN-100M)
#   recovered = (4.12109 - best_val) / (4.12109 - 3.58075)
#   CAP FIXED     best_val <= 3.63075   (within 0.05 of the twin) -> the cap WAS the cost
#   PARTIAL       3.63075 < best_val <= 4.07109  (>= 10% of the gap recovered)
#   NO CHANGE     4.07109 < best_val <= 4.17109  (within 0.05 of k=1024)
#   WORSE         best_val > 4.17109
set -uo pipefail
export PATH="/usr/local/bin:/usr/bin:/bin:$HOME/.local/bin"
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
PY=/home/yahya/hermes-env/bin/python
export OMP_NUM_THREADS=6 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export GLASSNET_TOPK=2048

echo "=== k=2048 GlassLayer arm: dense_day_sft 12000 steps, lr 1e-4, fresh init ==="
SPEAK_SIZE=100M SPEAK_STEPS=12000 SPEAK_LR=1e-4 SPEAK_OUT=lens/runs/roll-K2048-100M \
  nice -n 19 ionice -c 3 $PY -u dense_day_sft.py >> lens/runs/k2048_sft.log 2>&1
echo "k2048 sft rc=$?"

nice -n 19 ionice -c 3 $PY -u eval_speech.py lens/runs/roll-K2048-100M/best.pt > lens/runs/k2048_gate.txt 2>&1
echo "k2048 eval_speech rc=$?"
$PY -u lens/scripts/k2048_verdict.py > lens/runs/K2048-VERDICT.txt 2>&1
echo "k2048 verdict rc=$?"
tail -3 lens/runs/K2048-VERDICT.txt
echo "OUTCOME: K2048_DONE"
