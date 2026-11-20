#!/bin/bash
# FLAW 2's REPAIR MEASURED: does a second recurrent layer help, and is layer 1 meaningful on its own?
#
# The audit: the shipped core was 1.3% of the parameters (Wh alone), one tanh step cannot compose two operations, and the effective
# context measured 2 tokens. lens/model2.py adds a second recurrent layer AND gives layer 1 its own readout trained on the same
# next-token objective (deep supervision + transparency). Its gradient gate passes at 4.026e-10.
#
# BASELINE IS ALREADY MEASURED, so only one arm needs to run: winoff from the window-bank script is the SAME trainer family, tied
# readout, K=0, 1200 steps, seed 0, and scored HELD-OUT 6.07% (loss 6.5013). The models differ by the second layer and its
# readout: 1,684,224 vs 1,848,320 params, so this is a +9.7% parameter change, reported, not hidden.
#
# PREDICTIONS, WRITTEN BEFORE THE RUN:
#   P1 depth2 beats the single-layer baseline (6.07%) by >= 0.5 points - depth is the capacity repair the audit ordered
#   P2 layer 1's own readout scores above zero and within ~2 points of layer 2, i.e. each layer is meaningful on its own
#   P3 the two layers do NOT produce identical predictions (layer 1 is not a copy of layer 2)
# FALSIFIER for P1: depth2 at or below 6.07% means depth is not the lever at this budget and size, and the audit's item 2 is wrong -
#   in that case the next repair is FLAW 4 (the 5.34% <unk> positions) rather than more depth.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
STEPS=${STEPS:-1200}
echo "=== depth2 (two layers + per-layer readout) $(date '+%F %T') steps=$STEPS ==="
env -u PYTHONPATH -u PYTHONHOME STEPS="$STEPS" BATCH=16 SEED=0 CK_PREFIX=depth2 AUX_W=0.3 \
  LOG=lens/runs/DEPTH2.txt EVAL_CHUNKS=104 nice -n 19 ionice -c3 taskset -c 4,5 \
  .venv-gpu/bin/python3 -u lens/scripts/train_model2_chat.py 2>&1 | grep -E 'RUN start|step [0-9]+/1200|HELD-OUT|PER-LAYER' | tail -8
echo "--- versus the single-layer baseline ---"
grep -E 'HELD-OUT' lens/runs/WIN-winoff.txt | tail -1
grep -E 'HELD-OUT|PER-LAYER' lens/runs/DEPTH2.txt | tail -2
echo "DEPTH-ARM COMPLETE"
