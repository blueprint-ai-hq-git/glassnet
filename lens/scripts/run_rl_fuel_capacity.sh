#!/bin/bash
# HOW MUCH TRAINING DOES THE FUEL NEED? (2026-11-14, follows docs/history/RL-FUEL-CHECK.md)
#
# The fuel check found ZERO correct samples in 12,800 draws on the generalising split (a+b >= 10) after the 400-step warm
# start this project uses. That explains all 13 acc_gen = 0.00 measurements: the reward was always wrong, so the gradient
# was always empty. The task itself is not unreachable - supervised training on both digits reaches 34.66% +/- 6.16 - so the
# open question is how much TRAINING (and, if that is not enough, how much CAPACITY) the fuel needs before a single correct
# sample exists to reinforce.
#
# This sweeps warm-start length with everything else fixed: the model is the same 7,342-parameter TinyAdd, the split is the
# same, G = 64, 200 prompts, 12,800 draws per point. Nothing is trained on gen data - that would be imitation, and the whole
# point is verifier-only learning.
#
# ARMS: warm start 400 (the shipped setting), 2000, 8000 supervised steps on sums <= 9.
#
# PREDICTIONS, WRITTEN BEFORE THE RUN:
#   P1  fuel appears by 2000 warm-start steps - at least 1% of gen prompts produce a correct sample at G = 64, because a
#       better-fitted model on sums <= 9 should generalise a little into two-digit answers;
#   P2  the correct-sample rate rises monotonically with warm-start length (400 < 2000 < 8000);
#   P3  even at 8000 steps the per-prompt rate stays below the 0.10 curriculum band, so the band must be widened downwards
#       for this task rather than the objective redesigned.
# FALSIFIER: zero correct samples at 8000 warm-start steps too means CAPACITY is the binding limit at 7,342 parameters, and
# the RL line must scale the task model before any verifier-only method can be tested at all - reporting RL numbers below
# that size is reporting noise.
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
OUT=lens/runs/RL-FUEL-CAPACITY.txt
: > "$OUT"
for W in 400 2000 8000; do
  echo "=== warm start $W steps, G=64, 200 gen prompts ===" | tee -a "$OUT"
  nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/fuel_check.py --warm "$W" --group 64 --prompts 200 \
    2>&1 | grep -E 'correct answers|prompts with|mean per-prompt|P1 |P2 |FALSIFIER' | tee -a "$OUT"
done
echo "RL-FUEL-CAPACITY COMPLETE" | tee -a "$OUT"
