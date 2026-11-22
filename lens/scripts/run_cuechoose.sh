#!/bin/bash
# CAN THE MODEL WRITE WHICH CONCEPT IT USED? (2026-11-22 16:24)
#
# THE REDIRECT: the 36 concepts I chose do not carry the answer (concept route reproduces the model answer 5.5-18%; three readouts all
# land at or below the existing head's 23.2%; and training concept layers of width 8-72 on real text never beat the baseline). The
# written-working models, by contrast, carry the answer at 100.0% - and there the MODEL decides what to write.
#
# This is the smallest honest test of that difference. One cue token in the input says which rule applies ("take the larger digit" or
# "take the smaller digit"). The model must write THREE tokens:
#
#     [which rule it used] [position of the digit that rule picks] [that digit]
#
# The rule changes per example, so the first token cannot be a constant: it has to be read from the cue and reported. That is a concept
# the model states about its own reasoning, not a name I attached afterwards.
#
# PREDICTIONS, WRITTEN BEFORE THE RUN:
#   P1 the reason token is correct on >= 95% of held-out examples (it can state which rule it used).
#   P2 all three tokens correct on >= 90% (the stated reason is usable, together with the answer).
# FALSIFIER: reason below 80% -> the model can pick the right digit while being unable to say which rule it followed, which means
#   written reasons only work for a FIXED rule and the repair needs something else for a rule it must choose.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
RUN_TAG=${RUN_TAG:-$(date +%Y%m%d-%H%M)}
OUT=lens/runs/CUECHOOSE-${RUN_TAG}.txt
: >> "$OUT"
echo "=== can the model write WHICH rule it used? 3 seeds, $(date '+%F %T') ===" | tee -a "$OUT"
for S in 0 1 2; do
  LOG="lens/runs/chain_cue_s${S}_${RUN_TAG}.out"
  echo "--- seed $S ---" | tee -a "$OUT"
  env -u PYTHONPATH -u PYTHONHOME PYTHONPATH=. nice -n 19 ionice -c3 taskset -c 6,7 \
    .venv-gpu/bin/python3 -u lens/explain_emit.py --task cuechoose --steps 6000 --batch 32 --d 64 --layers 2 --heads 4 \
    --lr 0.02 --seed "$S" --n-eval 200 > "$LOG" 2>&1
  RC=$?
  if ! grep -q 'RESULT' "$LOG"; then echo "  seed $S CRASHED rc=$RC" | tee -a "$OUT"; tail -4 "$LOG" | tee -a "$OUT"; continue; fi
  grep -E 'step 6000/' "$LOG" | tail -1 | tee -a "$OUT"
  grep -E 'cue=|RESULT|^P1 |OUTCOME' "$LOG" | tail -6 | tee -a "$OUT"
done
echo "CUECHOOSE COMPLETE" | tee -a "$OUT"
cp "$OUT" lens/runs/CUECHOOSE-DONE
