# 8M at half the step: 26.63%, and the 0.5 curve is now complete at three rungs

`DATASCALE-8M-OPT05.txt`, finished 18:40:44, exit 0. Epoch 3 line + final line; provenance 1 arm, 0 problems.

    8M windows, gates off, seed 0, 3 epochs, OUR step rule at --opt-lr 0.5
    VAL    26.63%      ASST 28.65%      ppl 77.86      concepts 36/36
    path   25.91 (88.57) -> 26.39 (80.74) -> 26.63 (77.86)
    mechanical  0 agreement-step, 0 gate-step lines, METHOD = OURS STEP RULE, GATES OFF

## X1-X5

| # | prediction | result | verdict |
|---|---|---|---|
| X1 | lands 25.7 - 27.3% (constant handicap) | 26.63% | **INSIDE** |
| X2 | shape held: middle point between 4M and 16M | 26.06 < **26.63** < 26.76 | **HELD** |
| X3 | ppl < 85.60 | 77.86 | **PASS** |
| X4 | 0 gate lines, METHOD ours | 0 / 0 | **PASS** |
| X5 | concepts >= 36 | 36/36 | **PASS** |
| C4 | ep3 >= ep2 | 26.63 > 26.39 | **PASS** |

## The two curves, now both complete at 4M / 8M / 16M

    opt-lr 1.0     4M 23.74    8M 24.51    16M 24.58     step deltas -0.77, -0.07
    opt-lr 0.5     4M 26.06    8M 26.63    16M 26.76     step deltas -0.57, -0.13

Three things this settles, each measured rather than argued:

1. **The step is worth ~2.1-2.3 pp at every rung tried** - 2.32 at 4M, 2.12 at 8M, 2.18 at 16M. Four times apart in update
   count at the extremes, same size. It is a constant handicap, not a scale effect, and every published gates-off level
   sits that far below its own configuration's reach.
2. **The flattening is real, not an artefact of the big step.** Lifting the whole curve by ~2.2 pp did not change its shape:
   both step sizes lose almost everything after 8M (+0.57 then +0.13 at 0.5; +0.77 then +0.07 at 1.0).
3. **The best number in this ladder is now 26.76%** (16M at 0.5), not 24.58%. That is still far below the full-corpus d256
   record (35.72% by position, `docs/history/STATE.md:146`) and far below the d512 headline (37.37%).

## What is not claimed

* One seed per rung; this rule's spread is 1.89 pp, so "~2.2 pp" is a magnitude, not a two-decimal measurement.
* `--opt-lr 0.5` is only "better than 1.0". Whether it is near-optimal is untested: 0.25 is the obvious next probe and it is
  queued at 4M (~25 min).
* 500k and 2M were not re-run at 0.5; their published levels still carry the old step and are labelled so.
* The gates remain off throughout this curve, and width remains d=256.
