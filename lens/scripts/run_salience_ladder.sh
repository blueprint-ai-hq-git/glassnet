#!/bin/bash
# L3 SALIENCE LEARNABILITY LADDER (2026-11-21 11:45)
#
# WHY: three separate defects have now been found in this probe, the third one dangerous because it looked like success - the model
# learned to emit PAD at the padding positions (5 supervised slots) instead of answering the question (1 slot), which produced a
# beautiful loss of 0.387 with 8% accuracy, below the 10% chance line. With the mask fixed the loss sits at ln(10)=2.30, which is the
# honest "nothing learned yet" signal.
#
# WHAT IS STILL UNKNOWN: whether the remaining failure is the TASK or the MODEL. Guessing wastes hours, so this runs the ladder:
#   copy      one digit, random position, answer = that digit       <- positive control; MUST learn or the plumbing is broken
#   sum2fix   two digits at positions 0,1, answer = (d1+d2)%10       <- positional cue available
#   sum2      two digits at RANDOM positions, answer = (d1+d2)%10    <- hardest; relevance must come from content
#
# PREDICTIONS, WRITTEN BEFORE THE RUN:
#   L1 copy reaches >= 90% answer accuracy -> the model and the plumbing can learn a one-position task, so any later failure is about
#      the task, not the code.
#   L2 sum2fix reaches >= 90% -> the model can use a positional cue.
#   L3 sum2 (random positions): reported as measured. If L1 and L2 pass and L3 does not, the honest finding is that this model cannot
#      discover which of several equally-plausible inputs matters - which is exactly the habit the salience layer is supposed to give,
#      and it would have to be added as a supervised signal rather than expected to emerge.
# FALSIFIER: if L1 fails (< 90% on copy), the probe or the model is broken and NO salience certificate may be issued until it is fixed.
#
# This runner does NOT abort the ladder on one bad arm (the previous version did, which is why two configs never ran).
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
RUN_TAG=${RUN_TAG:-$(date +%Y%m%d-%H%M)}
OUT=lens/runs/SALIENCE-LADDER-${RUN_TAG}.txt
: >> "$OUT"
FAILED=0
echo "=== salience learnability ladder, $(date '+%F %T') ===" | tee -a "$OUT"
for TASK in copy sum2fix sum2; do
  LOG="lens/runs/chain_sal_ladder_${TASK}_${RUN_TAG}.out"
  echo "--- task $TASK ---" | tee -a "$OUT"
  env -u PYTHONPATH -u PYTHONHOME PYTHONPATH=. nice -n 19 ionice -c3 taskset -c 10,11 \
    .venv-gpu/bin/python3 -u lens/salience.py --steps 2000 --head-steps 1 --n-truth 4 --n-eval 2 \
    --n-pos 8 --d 48 --layers 2 --heads 4 --lr 0.02 --task "$TASK" > "$LOG" 2>&1
  RC=$?
  STEPLINE=$(grep -E 'step 2000/' "$LOG" | tail -1)
  ACCLINE=$(grep -E 'ANSWER ACCURACY' "$LOG" | tail -1)
  if [ $RC -ne 0 ] || [ -z "$STEPLINE" ]; then
    echo "  task $TASK FAILED rc=$RC" | tee -a "$OUT"; tail -4 "$LOG" | tee -a "$OUT"; FAILED=$((FAILED+1)); continue
  fi
  echo "  $STEPLINE" | tee -a "$OUT"
  echo "  $ACCLINE" | tee -a "$OUT"
done
echo "--- verdicts ---" | tee -a "$OUT"
for TASK in copy sum2fix sum2; do
  A=$(grep -E 'ANSWER ACCURACY' "lens/runs/chain_sal_ladder_${TASK}_${RUN_TAG}.out" 2>/dev/null | grep -oE '[0-9.]+%' | head -1)
  echo "  $TASK: answer accuracy $A" | tee -a "$OUT"
done
echo "SALIENCE-LADDER COMPLETE (failed arms: $FAILED)" | tee -a "$OUT"
