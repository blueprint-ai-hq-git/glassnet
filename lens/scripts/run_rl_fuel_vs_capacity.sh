#!/bin/bash
# FUEL vs CAPACITY: at what model size does a correct sample first appear? (2026-11-14)
#
# WHAT IS ALREADY MEASURED: on the generalising split (a+b >= 10) the shipped 7,342-parameter model produces ZERO correct
# samples in 12,800 draws, and it stays at zero when the warm start is lengthened to 2,000 and 8,000 steps
# (lens/runs/RL-FUEL-CAPACITY.txt). By the falsifier written before that sweep, TRAINING LENGTH is not the limit - CAPACITY is.
#
# TinyAdd(d, hidden) is already parameterised, so capacity can be swept without changing the model's code or the task.
#
# ARMS (warm start 2,000 steps on sums <= 9, then 200 gen prompts x G=64 = 12,800 draws each):
#   (d 16, hidden  64)   the shipped model, 7,342 parameters   - reference, expected zero
#   (d 32, hidden 128)   ~4x wider
#   (d 64, hidden 256)   ~16x wider
#
# PREDICTIONS, WRITTEN BEFORE THE RUN:
#   P1  fuel appears at or before (64, 256): at least 1% of gen prompts produce a correct sample at G = 64;
#   P2  the correct-sample rate rises monotonically with capacity (16/64 < 32/128 < 64/256);
#   P3  the smallest capacity that shows fuel is at most 16x the shipped parameter count.
# FALSIFIER: zero fuel even at (64, 256) means sampling two-digit answers needs supervised exposure to them, not more
# parameters, and verifier-only RL is not testable on this task at all - the line must move to a task where fuel can be
# constructed, instead of being tuned on this one.
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
OUT=lens/runs/RL-FUEL-VS-CAPACITY.txt
: > "$OUT"
for cfg in "16 64" "32 128" "64 256"; do
  set -- $cfg
  echo "=== d $1 hidden $2, warm start 2000, G=64, 200 gen prompts ===" | tee -a "$OUT"
  nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/fuel_check.py --d "$1" --hidden "$2" --warm 2000 \
    --group 64 --prompts 200 2>&1 | grep -E 'model:|correct answers|prompts with|mean per-prompt|P1 |P2 ' | tee -a "$OUT"
done
echo "RL-FUEL-VS-CAPACITY COMPLETE" | tee -a "$OUT"
