#!/bin/bash
# LAYER 3 SALIENCE - find a probe the model can actually learn, then certify the layer (2026-11-21 11:35)
#
# WHAT THE SMOKES TAUGHT (both defects were real and are recorded, not hidden):
#  1. The first probe trained on all 13 positions, so 12 unpredictable NOISE positions ate the model: 2000 steps -> 10-20% answer
#     accuracy against 10% chance, loss stuck at 2.5. Fixed by supervising ONLY the answer position.
#  2. The first certificate scored AUROC 0.9213 against the label "this token is a digit". That label is readable straight off the
#     token id, so the layer looked brilliant while the model could not answer the probe at all - a leak, exactly the "never construct
#     the phenomenon you test for" trap. Fixed: the label is now the TWO positions the MEASURED ablation says matter most, and
#     12 positions was reduced to 8 so the probe is learnable in budget.
#
# THIS RUN: stage 1 finds a configuration that actually learns the probe (answer accuracy >= 90%), because an unlearned model makes
# every ablation meaningless (the script now REFUSES to give a verdict below 90% and prints INVALID_INSTRUMENT).
#
# PREDICTIONS, WRITTEN BEFORE THE RUN:
#   Stage 1 goal: answer accuracy >= 90% on the 8-position probe.
#   If a configuration reaches it, the same script prints P1/P2/P3 for the layer; if none does, the honest report is that the probe
#   cannot be learned at this size and the certificate waits - no verdict is taken from a broken instrument.
set -uo pipefail
cd /home/yahya/"$(echo HARD DISK 4)" || cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
RUN_TAG=${RUN_TAG:-$(date +%Y%m%d-%H%M)}
OUT=lens/runs/SALIENCE-${RUN_TAG}.txt
: >> "$OUT"
echo "=== L3 salience: learnability sweep on the 8-position probe, $(date '+%F %T') ===" | tee -a "$OUT"
for CFG in "8 64 3 0.02 4000" "8 96 3 0.02 4000" "6 64 3 0.02 4000"; do
  set -- $CFG
  POS=$1; D=$2; L=$3; LR=$4; ST=$5
  LOG="lens/runs/chain_salience_p${POS}_d${D}_l${L}_${RUN_TAG}.out"
  echo "--- positions $POS, d $D, layers $L, lr $LR, steps $ST ---" | tee -a "$OUT"
  env -u PYTHONPATH -u PYTHONHOME PYTHONPATH=. nice -n 19 ionice -c3 taskset -c 10,11 \
    .venv-gpu/bin/python3 -u lens/salience.py --steps "$ST" --head-steps 1 --n-truth 4 --n-eval 2 \
    --n-pos "$POS" --d "$D" --layers "$L" --heads 4 --lr "$LR" > "$LOG" 2>&1
  grep -E 'step [0-9]+/|DIVERGED' "$LOG" | tail -2 | tee -a "$OUT"
done
echo "SALIENCE-SWEEP COMPLETE" | tee -a "$OUT"
