#!/bin/bash
# THE PAYOFF ANALYSIS: paired-by-seed comparison of both widths at 9 epochs.
#
# Runs the moment the seed arms finish, so the verdict cannot be assembled by hand-picking a rule. Uses
# tools/compare_arms.py --paired, which prints every endpoint rule and the per-seed differences.
#
# HARDENED 2026-11-14 08:50 after a REAL BUG was found: the trainer APPENDS to <out>_history.jsonl, so an arm that was
# killed and re-run into the same name holds TWO runs in one file (d512_e9_s2 had epochs 1..6,1..6). Reading that file
# whole would have produced a headline number built from two different runs, with a plausible-looking shape. Every input
# is now passed through tools/tail_run.py, which emits only the last run and reports how many runs it found.
#
# Arms in:  d1024 9 epochs seeds 0,1,2   (seed 0 = exposure_d1024_e9_s0, seeds 1,2 = d1024_e9_s1/s2)
#           d512  9 epochs seeds 0,1,2   (seed 0 = exposure_d512_e9_s0, seeds 1,2 = d512_e9_s1/s2)
#
# PREDICTIONS, WRITTEN BEFORE THE LAST ARMS FINISHED:
#   P1  the paired mean over 3 seeds stays positive under ALL FOUR endpoint rules;
#   P2  the paired mean under best-of-N is between +0.8 and +2.5 (the seed-0 value was +1.30);
#   P3  at least 2 of the 3 seed pairs are positive under best-of-N.
# FALSIFIER: if any seed pair is negative under best-of-N, or the paired mean falls below +0.5, the matched-training
# width claim is NOT established and the public document gets corrected a third time.
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
while pgrep -x sober > /dev/null || pgrep -x RobloxPlayer > /dev/null || pgrep -x cs2 > /dev/null; do sleep 60; done
while pgrep -f "train_chat.py" > /dev/null || pgrep -f "train_copy_task.py" > /dev/null; do sleep 30; done

TMP=lens/runs/verdict-input
mkdir -p "$TMP"
EXTRACT=".venv-gpu/bin/python3 tools/tail_run.py"
for arm in exposure_d1024_e9_s0 d1024_e9_s1 d1024_e9_s2 exposure_d512_e9_s0 d512_e9_s1 d512_e9_s2; do
  SRC="lens/runs/chat/${arm}_history.jsonl"
  if [ ! -f "$SRC" ]; then echo "MISSING $SRC - refusing to print a verdict on incomplete arms" ; exit 2; fi
  $EXTRACT "$SRC" > "$TMP/${arm}.jsonl" 2>> "$TMP/extract.log"
  echo "extracted $arm: $(wc -l < "$TMP/${arm}.jsonl") epochs"
done

OUT=lens/runs/PAIRED-VERDICT-9EP.txt
{
echo "PAIRED-BY-SEED VERDICT AT MATCHED 9-EPOCH TRAINING"
echo "generated $(date '+%F %T') by tools/compare_arms.py --paired"
echo "each input reduced to its LAST run by tools/tail_run.py (see $TMP/extract.log for how many runs were found)"
echo
.venv-gpu/bin/python3 tools/compare_arms.py --paired \
  "$TMP/exposure_d1024_e9_s0.jsonl" "$TMP/d1024_e9_s1.jsonl" "$TMP/d1024_e9_s2.jsonl" \
  --paired \
  "$TMP/exposure_d512_e9_s0.jsonl" "$TMP/d512_e9_s1.jsonl" "$TMP/d512_e9_s2.jsonl"
} > "$OUT" 2>&1
echo "verdict written to $OUT"
tail -20 "$OUT"
echo "PAIRED-VERDICT COMPLETE"
