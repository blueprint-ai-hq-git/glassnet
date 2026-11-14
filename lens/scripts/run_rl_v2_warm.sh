#!/bin/bash
# LENS-PG v2 vs v1, SECOND ATTEMPT - with a warm start, because the first attempt measured a floor (2026-11-14)
#
# WHAT THE FIRST ATTEMPT FOUND AND WHY IT CANNOT ANSWER THE QUESTION: both arms - v1 (group 8, 800 steps) and v2 (group 16,
# 400 steps) - finished at acc_in 0.00 and acc_gen 0.00 on 3 seeds each. Zero on both sides is a FLOOR, not a tie: the
# outcome metric cannot separate two arms that both learn nothing. So the falsifier "within 1 point of v1" fired for a
# reason that invalidates the test as designed, and I will not read it as evidence against v2.
# One thing the first attempt DID establish, because it does not depend on the outcome: v2 more than halves the dead-group
# rate - 59.9% dead at group 8 vs 28.9% dead at group 16, 3 seeds each (lens/runs/RL-V2-VERDICT.txt).
#
# THE FIX: a supervised warm start, which is how this project's earlier RL arms actually ran (400 warm + 400 RL in
# docs/RL-DENSITY.md). Warm start makes the starting policy non-zero, so both arms begin above the floor and a difference
# can exist at all.
#
# EQUAL COMPUTE: 400 warm-start steps for both arms, then 6,400 sampled continuations each
#   v1: group 8  x 800 RL steps   v2: group 16 x 400 RL steps
#
# PREDICTIONS, WRITTEN BEFORE THIS RUN:
#   P0  both arms finish ABOVE the floor (acc_in > 0) - otherwise this attempt is uninformative again and the task needs
#       an easier setting, not a better estimator;
#   P1  v2 keeps dead_fraction under 0.50 at group 16;
#   P2  v2 moves acc_gen above zero (never achieved in 9/9 earlier arms);
#   P3  v2 beats v1 on acc_in by at least 2 points at equal compute.
# FALSIFIER: with P0 satisfied, if v2 is within 1 point of v1 on acc_in, the variance gate / curriculum / repetition
# machinery does not change outcomes and the binding constraint is the reward or the task, not the estimator.
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
mkdir -p lens/runs/rl_v2b
OUT=lens/runs/RL-V2-VERDICT-WARM.txt
: > "$OUT"
for S in 0 1 2; do
  echo "=== seed $S : v1 warm-started (400 warm + 800 RL @ group 8) ===" | tee -a "$OUT"
  nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/rl_compare.py --arm rl --task sum \
    --sft_steps 400 --steps 800 --batch 16 --group 8 --device cpu --lr 0.05 --seed $S --out lens/runs/rl_v2b \
    2>&1 | grep -E 'RESULT|signal|warm start|after warm' | tee -a "$OUT"
  echo "=== seed $S : v2 warm-started (400 warm + 400 RL @ group 16 + v2 flags) ===" | tee -a "$OUT"
  nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/rl_compare.py --arm rl --task sum \
    --sft_steps 400 --steps 400 --batch 16 --group 16 --device cpu --lr 0.05 --seed $S --out lens/runs/rl_v2b \
    --lens-adv-clip 3.0 --lens-rep 0.2 --lens-band 0.10,0.90 \
    2>&1 | grep -E 'RESULT|signal|warm start|after warm|curriculum' | tee -a "$OUT"
done
echo "RL-V2-WARM COMPLETE" | tee -a "$OUT"
