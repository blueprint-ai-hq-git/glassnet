#!/bin/bash
# LAYER 3 SALIENCE - learnability sweep (2026-11-21 11:40, relaunch)
#
# WHY THIS RELAUNCH EXISTS: the first version ran three arms that all died on a CompileError ("name L_IN is used prior to global
# declaration") and the script still printed SALIENCE-SWEEP COMPLETE with rc 0, because it never checked the arm's exit code. A crash
# must never be able to look like a finished run, so every arm now checks rc, prints the tail of its log when it fails, and the whole
# script exits non-zero. The syntax check that missed it was `ast.parse`, which does not compile; `python -m py_compile` is used now.
#
# WHAT THE FIRST SMOKES TAUGHT (kept, both were real defects):
#  1. training on all 13 positions let 12 unpredictable NOISE positions eat the model (2000 steps -> 10-20% answer acc vs 10% chance).
#     Fixed: supervise only the answer position.
#  2. the certificate scored AUROC 0.9213 against "this token is a digit", a label readable straight off the token id - a leak.
#     Fixed: the label is now the two positions the MEASURED ablation says matter most, and no verdict is issued below 90% answer acc.
#
# PREDICTIONS: a configuration reaches >= 90% answer accuracy on the probe (otherwise the certificate is not earned and the honest
# report is that the probe cannot be learned at this size). Then P1 AUROC >= 0.90, P2 beats the hidden-norm baseline by +0.02,
# P3 Spearman >= 0.50. FALSIFIER: AUROC < 0.70 -> L3 FAILED.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
RUN_TAG=${RUN_TAG:-$(date +%Y%m%d-%H%M)}
OUT=lens/runs/SALIENCE-${RUN_TAG}.txt
: >> "$OUT"
echo "=== L3 salience: learnability sweep, 8-position probe, $(date '+%F %T') ===" | tee -a "$OUT"
for CFG in "8 64 3 0.02" "8 96 3 0.02" "6 64 3 0.02"; do
  set -- $CFG
  POS=$1; D=$2; L=$3; LR=$4
  LOG="lens/runs/chain_salience_p${POS}_d${D}_l${L}_${RUN_TAG}.out"
  echo "--- positions $POS, d $D, layers $L, lr $LR ---" | tee -a "$OUT"
  env -u PYTHONPATH -u PYTHONHOME PYTHONPATH=. nice -n 19 ionice -c3 taskset -c 10,11 \
    .venv-gpu/bin/python3 -u lens/salience.py --steps 4000 --head-steps 1 --n-truth 4 --n-eval 2 \
    --n-pos "$POS" --d "$D" --layers "$L" --heads 4 --lr "$LR" > "$LOG" 2>&1
  RC=$?
  if [ $RC -ne 0 ]; then
    echo "  ARM FAILED rc=$RC - tail of $LOG:" | tee -a "$OUT"
    tail -6 "$LOG" | tee -a "$OUT"
    exit 1
  fi
  STEPLINE=$(grep -E 'step 4000/' "$LOG" | tail -1)
  if [ -z "$STEPLINE" ]; then
    echo "  ARM FINISHED WITHOUT REACHING STEP 4000 - refusing to count it:" | tee -a "$OUT"
    tail -6 "$LOG" | tee -a "$OUT"
    exit 1
  fi
  echo "  $STEPLINE" | tee -a "$OUT"
done
echo "SALIENCE-SWEEP COMPLETE" | tee -a "$OUT"
