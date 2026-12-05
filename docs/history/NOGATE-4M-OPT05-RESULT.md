# 4M at half the step: 26.06%, +2.32 pp - the step effect is not a 16M artefact

`DATASCALE-4M-OPT05.txt` (final line), finished 17:01:00, exit 0.

    4M windows, gates off, seed 0, 3 epochs, OUR step rule at --opt-lr 0.5
    VAL    26.06%      ASST 27.98%      ppl 85.60      concepts 36/36
    path   24.83 (102.96) -> 25.77 (89.85) -> 26.06 (85.60)
    mechanical  0 agreement-step, 0 gate-step lines, METHOD = OURS STEP RULE, GATES OFF
    provenance  1 arm verified, 0 problems

## The pre-registered verdicts (W1-W5)

| # | prediction | result | verdict |
|---|---|---|---|
| W1 | VAL > 23.74% by more than 1.0 pp, landing 24.8-26.5 | **26.06%** (+2.32 pp) | **PASS**, inside the band |
| W2 | ppl < 95.99 | 85.60 | **PASS** |
| W3 | 0 gate lines, METHOD ours | 0 / 0 | **PASS** |
| W4 | concepts >= 36 | 36/36 | **PASS** |
| W5 | ep3 >= ep2 | 26.06 > 25.77 | **PASS** |

**W1's falsifier is what makes this valuable.** It said: a result inside 23.24-24.74 would mean the step effect is
*scale-dependent*, biting only at 16M's 187,500 updates and not at 4M's 46,875. The arm landed at 26.06 - nowhere near the
band - so the effect is present at a quarter of the updates.

## The size of it, measured twice, in two regimes

    16M, opt-lr 1.0 -> 0.5    24.58 -> 26.76    +2.18 pp    (187,500 updates)
    4M,  opt-lr 1.0 -> 0.5    23.74 -> 26.06    +2.32 pp    ( 46,875 updates)

Two rungs, four times apart in update count, and the step is worth **~2.2-2.3 pp** at both. That is not a scale effect; it is
a property of this rule's step size at these scales, and it means **every gates-off level this project has published sits
about 2.2 pp below what its own configuration could reach** - 22.05 / 23.12 / 23.74 / 23.92 / 24.51 / 24.58 all included.

What survives untouched: the rung-to-rung deltas (a constant handicap cancels), and therefore the claim that the data axis
pays at this width. What does not survive: any reading of those levels as the ceiling, and the comparison against plain SGD,
which was never step-matched until today.

## The curve also flattens, at both step sizes

    opt-lr 1.0:  20k 12.18 -> 200k ~19.2 (3-seed mean) -> 500k 20.81 -> 2M 21.29 -> 4M 23.74 -> 8M 24.51 -> 16M 24.58
    opt-lr 0.5:                                  4M 26.06 ->            16M 26.76

At 0.5, quadrupling from 4M to 16M is worth +0.70 pp - the same flattening the 1.0 curve showed between 8M and 16M (+0.07
after +0.77 from 4M to 8M). So the flattening is not an artefact of the step either; raising the level moved the whole curve
up without changing its shape.

## Limits

* One seed at each rung. This rule's spread is 1.89 pp, so "~2.2 pp" is a magnitude, not a measurement to two decimals.
* ppl and ASST are read from the same lines as always; the ASST figure is on the epoch line (`DATASCALE-4M-OPT05.txt:154` for ASST, `:155` for the concept audit), the concept audit on
  the final line.
* It does not re-run 500k, 2M or 8M at 0.5; 8M is queued because it closes the 4M-8M-16M curve at the better step.
