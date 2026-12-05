#!/bin/bash
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"   # resolved from this file, no machine path
# THE RANKS-50+ EXPERIMENT: the measured headroom, with the loss finally pointed at it.
#
# WHAT THE MEASUREMENT SAID (104 windows, win6koff ep6000): the model is a TOP-50 predictor. Ranks 21-50 sit at 24.05% accuracy, ranks 50-100 collapse to
# 0.22%, and ranks 100-500 are exactly 0.00% across 1,100 positions - a cliff, not a gradient. The top-20 default rate rises exactly where accuracy falls
# (95.12% at ranks 50-100), and the correct token's median rank is 63 with a top-100 hit rate of 59.22%, so the information is largely present.
#
# Calibration was tried and closed (global + gated both failed to replicate; 66% of the mid band sits at zero so re-ranking cannot lift it). So this arm
# changes the LOSS during training instead: positions whose TARGET ranks at or below RANK_MIN get RANK_BOOST weight, and only those. The rarity arms that
# re-weighted the whole vocabulary were refuted with a dose-response, which is why this one is targeted at the cliff.
#
# ONE CHANGE against win6kon (same seed, same data order, same bank, same steps): RANK_BOOST 1.0 -> 4.0 with RANK_MIN 50.
# The weighted loss gradient is verified: worst abs 3.366e-10 over 84 params; uniform weights reproduce the unweighted loss to 0.000e+00.
#
# PREDICTIONS, WRITTEN BEFORE THE RUN:
#   P1 ranks 50-500 accuracy rises above the 0.22% baseline  (it can only move if the weighting bites at all)
#   P2 overall accuracy does not fall by more than 2 points against win6kon - a boost that wrecks the top band is not a win
#   P3 the arm still beats the matched constant on the trainer's own line (the BEATS/BELOW line it prints)
# FALSIFIER: ranks 50-500 stay at or below 0.22% -> weighting the loss cannot teach the long tail, the limiter is the READOUT's capacity, and the next
#   experiment must change the readout (untied, or frequency-tiered capacity) rather than any loss setting.
set -uo pipefail
cd "$ROOT" || exit 1
unset PYTHONPATH PYTHONHOME
STEPS=${STEPS:-6000}
echo "=== ranks-50+ arm, RANK_BOOST=4 RANK_MIN=50, $STEPS steps, $(date '+%F %T') ===" | tee lens/runs/RANK50.txt
env -u PYTHONPATH -u PYTHONHOME BANK_IMPL=window K=8 TIE=1 STEPS="$STEPS" BATCH=16 SEED=0 \
  RANK_BOOST=4 RANK_MIN=50 CK_PREFIX=boost50 LOG=lens/runs/RANK50-arm.txt EVAL_CHUNKS=104 \
  taskset -c 6,7 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/scripts/train_tokmem_chat.py >> lens/runs/chain_rank50.out 2>&1
RC=$?
echo "trainer rc=$RC" | tee -a lens/runs/RANK50.txt
if [ "$RC" -ne 0 ]; then echo "RANK50 FAILED (trainer rc=$RC)" | tee -a lens/runs/RANK50.txt; exit 1; fi
echo "--- trainer line vs the paired control ---" | tee -a lens/runs/RANK50.txt
grep -E 'HELD-OUT' lens/runs/RANK50-arm.txt | tail -2 | tee -a lens/runs/RANK50.txt
grep -E 'HELD-OUT' lens/runs/WIN6K-on.txt | tail -1 | tee -a lens/runs/RANK50.txt
echo "--- sub-band split, boost arm vs control (P1/P2) ---" | tee -a lens/runs/RANK50.txt
for ck in win6kon_K8_ep${STEPS} boost50_K8_ep${STEPS}; do
  if [ -f "lens/runs/chat/${ck}.npz" ]; then
    echo "[$ck]" | tee -a lens/runs/RANK50.txt
    env -u PYTHONPATH -u PYTHONHOME NWIN=104 nice -n 19 ionice -c3 taskset -c 6,7 \
      .venv-gpu/bin/python3 -u tools/midband_split.py "lens/runs/chat/${ck}.npz" 2>&1 | grep -E 'sub-band|^    [0-9]|r21-500 accuracy|top-20 accuracy' | tee -a lens/runs/RANK50.txt
  else
    echo "[$ck] MISSING - cannot compare" | tee -a lens/runs/RANK50.txt
  fi
done
echo "RANK50 COMPLETE" | tee -a lens/runs/RANK50.txt
