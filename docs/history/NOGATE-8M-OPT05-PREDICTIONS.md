# 8M at the smaller step: does the 0.5 curve keep the same shape? (predictions, before the run)

2026-11-08 17:1x IST, written before `lens/scripts/run_datascale_8m_opt05.sh` is launched.

## Why

Two rungs now price the step:

    4M,  1.0 -> 0.5     23.74 -> 26.06     +2.32 pp   (46,875 updates)
    16M, 1.0 -> 0.5     24.58 -> 26.76     +2.18 pp   (187,500 updates)

Same effect size four times apart in update count, so the step is a constant handicap and the ladder's levels sit ~2.2 pp
low. What is still missing is the middle rung: at 0.5 the curve has 4M (26.06) and 16M (26.76) but nothing between, and the
1.0 curve rose +0.77 from 4M to 8M there. 8M at 0.5 costs ~50 min and fills the gap.

## Predictions

X1  **CONSTANT HANDICAP.** VAL in **25.7 - 27.3%**, i.e. the 1.0 value (24.51) plus 1.2-2.8 pp.
    FALSIFIER: above 27.3% means the step effect grows with data (the handicap is not constant and the ladder's shape is
    step-dependent); below 25.7% means it shrinks with data, which would make the 16M and 4M figures a coincidence.

X2  **SHAPE HELD.** The 0.5 curve rises 4M (26.06) -> 8M -> 16M (26.76) with the middle point between the ends.
    FALSIFIER: a middle point above both ends would mean the flattening claimed for 1.0 was an artefact of the bigger step.

X3  ppl < 84.47? No - that is the 16M value at 1.0. The honest bound is ppl < 95.99 (the 4M 1.0 value) and, more sharply,
    ppl < 85.60 (the 4M value at 0.5), since more data at the same step should not be worse calibrated than 4M at 0.5.

X4  0 agreement-step / 0 gate-step lines, METHOD = OURS STEP RULE.

X5  concepts >= 36.

## Limits

One seed (spread 1.89 pp for this rule), so X1's band is wide on purpose. It does not re-run 500k or 2M at 0.5; those stay
at the old step and must be labelled so.
