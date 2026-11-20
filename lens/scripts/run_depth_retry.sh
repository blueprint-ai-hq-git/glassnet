#!/bin/bash
# THE SINGLE PRE-REGISTERED RETRY: depth2 with a learning rate sized for a two-layer recurrence.
#
# The depth arm failed its falsifier (5.68% against a 6.07% baseline), but its TRAIN statistics show it was harder to optimise rather than merely
# worse: train EMA 9.18 against 7.05, held-out loss 8.42 against 6.50. A second layer was trained with the learning rate, init scale and clip of
# 1.0 that were chosen for a one-layer model. That is a confound, and the honest response is ONE retry with a single change, not a sweep.
#
# SINGLE CHANGE: LR0 0.03 -> 0.01. Everything else identical (two layers, per-layer readout, aux_w 0.3, 1200 steps, seed 0, tied readout, K=0).
#
# PRE-REGISTERED OUTCOMES (written before the run):
#   PASS: beats 6.07% by >= 0.5 points -> the falsifier result was an OPTIMISATION artefact and depth is back in play
#   FAIL: at or below 6.07%          -> the claim becomes "depth does not help at 1.8M params and 1200 steps", and the next repair is FLAW 4 (the
#                                       5.34% <unk> positions), not more architecture
#   EITHER WAY: this is the LAST learning-rate attempt on this question. A second retry after seeing this result would be fishing, not science.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
STEPS=${STEPS:-1200}
echo "=== depth2 retry, lr 0.01 (single change), $(date '+%F %T') ==="
env -u PYTHONPATH -u PYTHONHOME STEPS="$STEPS" BATCH=16 SEED=0 CK_PREFIX=depth2lr01 AUX_W=0.3 LR0=0.01 \
  LOG=lens/runs/DEPTH2-LR01.txt EVAL_CHUNKS=104 nice -n 19 ionice -c3 taskset -c 6,7 \
  .venv-gpu/bin/python3 -u lens/scripts/train_model2_chat.py 2>&1 | grep -E 'RUN start|step [0-9]+/1200|HELD-OUT|PER-LAYER|SELF-CHECK' | tail -6
echo "--- baseline for comparison ---"
grep -E 'HELD-OUT' lens/runs/WIN-winoff.txt | tail -1
grep -E 'HELD-OUT' lens/runs/DEPTH2.txt | tail -1
grep -E 'HELD-OUT' lens/runs/DEPTH2-LR01.txt | tail -1
echo "DEPTH-RETRY COMPLETE"
