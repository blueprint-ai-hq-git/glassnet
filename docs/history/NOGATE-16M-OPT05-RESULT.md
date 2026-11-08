# 16M at half the step: +2.18 pp, and still behind plain SGD

`DATASCALE-16M-OURS05.txt` (final line), finished 16:04:16, exit 0, after one external kill and a from-scratch restart.

    16M windows, gates off, seed 0, 3 epochs, OUR step rule at --opt-lr 0.5
    VAL    26.76%      ASST 28.85%      ppl 71.69      concepts 36/36
    path   26.74 (78.79) -> 26.85 (72.94) -> 26.76 (71.69)
    mechanical  0 agreement-step, 0 gate-step lines, METHOD = OURS STEP RULE, GATES OFF

## Z1-Z5, all decided by tools written before the run

| # | prediction | result | verdict |
|---|---|---|---|
| Z1 | accuracy recovers by > 0.5 pp vs the `opt-lr 1.0` arm | **+2.18 pp** (26.76 vs 24.58) | **PASS** |
| Z2 | lands 24.5 - 28.5% | 26.76% | **INSIDE** |
| Z3 | ppl <= 86.0 | 71.69 | **PASS** |
| Z4 | 0 gate lines, METHOD ours | 0 / 0 | **PASS** |
| Z5 | concepts >= 36 | 36/36 | **PASS** |
| C4 | ep3 >= ep2 | 26.76 < 26.85 | **FAIL** (-0.09) |

Provenance: 1 arm verified, 0 problems, best = ep3, sha/arrays/meta ok.

## What the step size does - and what it does not

Halving the step bought **+2.18 pp** and **12.78 of perplexity**. That is a large effect from one hyperparameter, and it
answers the question this arm was built for: the `1.0` step was overshooting at 187,500 updates, exactly as predicted at
10:45 from the flat-accuracy/falling-perplexity signature.

**But it does not rescue the rule.** At the better step our arm reaches 26.76% while plain SGD reached 28.30% on identical
data, seed and epochs - still **-1.54 pp** behind, down from -3.72 but not reversed. So today's finding splits in two:

* **part of the 16M loss was a bad step size** (2.18 of the 3.72 pp), a fixable configuration error;
* **the rest is the rule** (1.54 pp), and it points the opposite way to the 500k result.

The curve also shows the overshoot signature again, at a higher level: accuracy 26.74 -> 26.85 -> **26.76** while perplexity
kept falling 78.79 -> 72.94 -> 71.69. Even at 0.5, accuracy stops improving by epoch 3 while the model keeps getting more
confident. That is what C4's failure is measuring, and it is more informative than a pass would have been.

## The consequence that reaches the whole ladder

Every published gates-off level was produced at `--opt-lr 1.0`: 22.05 / 23.12 / 23.74 / 23.92 / 24.51 / 24.58. This arm
shows that step costs about **2.2 pp** at 16M. The ladder's rung-to-rung deltas survive (a constant handicap cancels), but
its **absolute levels are depressed by roughly this much**, so none of them should be quoted as the configuration's
ceiling. That is now stated on STATUS.

The cheap way to price it at the rung the ladder actually uses is a `0.5` arm at 4M (~25 min), which is queued.

## Limits

* One seed. This rule's own seed spread is 1.89 pp, so the *size* of the 2.18 pp step effect is uncertain even though its
  sign is not.
* It does not test the gates (off) or width (d=256).
* It does not revisit any ladder rung's number; it prices what the ladder's step probably cost.
