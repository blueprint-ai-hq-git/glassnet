# 4M at a quarter step: is 0.5 near-optimal, or only less bad than 1.0? (predictions, before the run)

2026-11-08 18:5x IST, written before `lens/scripts/run_datascale_4m_opt025.sh` is launched.

## Why

The 0.5 curve is now complete and the step is a constant handicap:

    4M   23.74 -> 26.06   (+2.32)      8M  24.51 -> 26.63   (+2.12)      16M  24.58 -> 26.76   (+2.18)

That says 0.5 beats 1.0. It does NOT say 0.5 is near the best value - both could be on the same side of an optimum, and the
rule's step is the only knob this ladder has never swept. `--opt-lr 0.25` at 4M costs ~25 min and answers the cheap version
of the question: moving one more doubling down the step.

## Predictions

V1  **0.5 IS NEAR THE OPTIMUM.** 0.25 lands **below** 26.06% - i.e. the smaller step overshoots in the other direction
    (too little movement per update at 46,875 updates).
    FALSIFIER: 0.25 at or above 26.06%+0.5 means the optimum is lower still, and the honest next probe is 0.125, not a
    ladder re-run.

V2  **MAGNITUDE.** Difference from 26.06 will be **small in absolute terms (|delta| < 1.5 pp)**. A step change that moved
    2.3 pp from 1.0 to 0.5 should not move another 2 pp from 0.5 to 0.25 if 0.5 is near the knee.

V3  ppl < 85.60 (the 4M value at 0.5) - harder to satisfy with a smaller step, so this is the direction that would surprise.

V4  0 agreement-step / 0 gate-step lines, METHOD = OURS STEP RULE.

V5  concepts >= 36.

## What this arm cannot settle

* One seed (split 1.89 pp), so V2's "small" is judged against that, and a 1.0 pp difference is not decisive either way.
* It says nothing about 8M or 16M; if 0.25 wins at 4M the optimum may differ by rung.
* It does not touch the gates or the width.
