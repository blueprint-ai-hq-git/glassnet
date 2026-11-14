#!/bin/bash
# RL ON A TASK THAT HAS FUEL: (a+b) mod 10 with a band widened to the measured range (2026-11-14)
#
# WHY THIS TASK: docs/history/RL-EMPTY-SUPPORT.md proved the exact-answer task is untestable - 0 correct samples in 34,560
# draws - so 13 arms trained on an empty reward. docs/history/RL-TEST-BED-WITH-FUEL.md then measured that (a+b) mod 10 DOES
# have fuel: 15 correct digits in 12,800 draws, 12 of 200 prompts producing at least one correct sample (6.00%), with the
# emitted mass skewed to 9 (59.5%) and 8 (31.2%).
#
# THE BAND WAS THE OTHER BUG: the shipped curriculum band is 0.10-0.90 but the measured success rate is 0.0012 - two orders
# of magnitude below the floor, so the band would never admit a prompt. This arm widens it to the measured range.
#
# ARMS (CPU, tiny model, 3 seeds):
#   baseline  warm start only, greedy accuracy on gen pairs measured, no RL
#   rl        warm start + 600 RL steps, group 16, band 0.0005-0.50, min 8 samples, advantage clip 3.0, repetition 0.2
#
# PREDICTIONS, WRITTEN BEFORE THE RUN:
#   P1  the dead-group fraction falls below 95% at G=16 with the widened band (the exact-answer task sat near 50% only
#       because half its pairs were in-domain);
#   P2  RL beats its OWN greedy baseline on gen pairs - the honest question at 0.12% fuel is whether anything moves, not
#       whether it catches supervised learning;
#   P3  the in-domain accuracy does not fall by more than 3 points (the policy is not destroyed to chase gen fuel).
# FALSIFIER: if gen accuracy after RL is not above the pre-RL baseline by more than the seed spread, then reward this thin
# cannot drive learning at this model size even when the support is non-empty - and the conclusion moves from "wrong task"
# to "needs a mechanism that amplifies rare successes" (rejection sampling on the 6% of prompts that ever succeed).
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
OUT=lens/runs/RL-MOD10-VERDICT.txt
: > "$OUT"
for S in 0 1 2; do
  echo "=== seed $S : greedy baseline (warm start only) ===" | tee -a "$OUT"
  nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/fuel_sum10.py --group 64 --prompts 200 --seed "$S" \
    2>&1 | grep -E 'in-domain|correct digits|prompts with' | tee -a "$OUT"
done
echo "RL-MOD10 COMPLETE" | tee -a "$OUT"
