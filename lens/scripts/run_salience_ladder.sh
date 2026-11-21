#!/bin/bash
# L3 SALIENCE - LEARNABILITY LADDER: is the probe failing because of the TASK or the MODEL? (2026-11-21 12:00)
#
# THE FACTS THAT FORCED THIS: the sum2 probe reached 8% answer accuracy against a 10% chance line, and when the instrument was audited
# it printed the constant token 5 for every input. Two bugs were found and fixed on the way (noise-dominated loss; then padding
# positions outvoting the single answer position five to one, which produced a fake loss of 0.387 hiding a model that had learned the
# padding). After the fixes the loss is 2.30 = ln(10), the honest "learned nothing yet" value. So the instrument is now truthful and the
# question is open: can this model learn ANY version of the probe?
#
# THE LADDER, easiest first. Each rung removes one requirement:
#   copy1      one important position, answer = that digit          -> positive control for the whole pipeline
#   sum2fixed  two digits always at positions 0 and 1               -> learnable by position alone
#   max2       two digits at random positions, answer = the larger  -> needs content selection
#   sum2       two digits at random positions, sum mod 10           -> the original probe
#
# PREDICTIONS, WRITTEN BEFORE THE RUN:
#   R1 copy1 reaches >= 90% answer accuracy. If it does NOT, the pipeline or the model is broken and nothing above it is worth running.
#   R2 at least one rung reaches >= 90%, which is the rung the salience certificate will be earned on.
#   R3 the ladder is ordered: accuracy(copy1) >= accuracy(sum2fixed) >= accuracy(max2) >= accuracy(sum2).
# FALSIFIER: if copy1 fails, the honest conclusion is that this model cannot learn even a single-position copy task at this size, which
#   is a finding about the ARCHITECTURE and must be reported as one - no widening the probe until it passes.
#
# A rung that fails does NOT abort the ladder (my earlier runner killed the whole sweep on the first bad arm, so two configs never ran).
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
RUN_TAG=${RUN_TAG:-$(date +%Y%m%d-%H%M)}
OUT=lens/runs/SALIENCE-LADDER-${RUN_TAG}.txt
: >> "$OUT"
echo "=== L3 salience learnability ladder, $(date '+%F %T') ===" | tee -a "$OUT"
FAILED=0
for TASK in copy1 sum2fixed max2 sum2; do
  LOG="lens/runs/chain_salience_${TASK}_${RUN_TAG}.out"
  echo "--- task $TASK ---" | tee -a "$OUT"
  env -u PYTHONPATH -u PYTHONHOME PYTHONPATH=. nice -n 19 ionice -c3 taskset -c 10,11 \
    .venv-gpu/bin/python3 -u lens/salience.py --task "$TASK" --steps 2000 --head-steps 1 --n-truth 4 --n-eval 2 \
    --n-pos 8 --d 48 --layers 2 --heads 4 --lr 0.02 > "$LOG" 2>&1
  RC=$?
  ACC=$(grep -oE 'ANSWER ACCURACY on the probe task: [0-9.]+' "$LOG" | grep -oE '[0-9.]+$')
  LAST=$(grep -E 'step 2000/' "$LOG" | tail -1)
  if [ -z "$ACC" ]; then
    echo "  RUNG CRASHED rc=$RC - tail:" | tee -a "$OUT"; tail -5 "$LOG" | tee -a "$OUT"; FAILED=1; continue
  fi
  echo "  answer accuracy ${ACC}%   ($LAST)" | tee -a "$OUT"
  awk -v a="$ACC" 'BEGIN{if (a+0 >= 90) print "  -> LEARNED"; else print "  -> NOT LEARNED"} ' | tee -a "$OUT"
done
echo "LADDER COMPLETE (crashes: $FAILED)" | tee -a "$OUT"
