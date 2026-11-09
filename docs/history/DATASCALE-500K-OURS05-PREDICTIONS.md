# 500k with our rule at opt-lr 0.5: the empty cell under our one winning rung (predictions, before the run)

2026-11-09 09:45 IST, written before `lens/scripts/run_datascale_500k_ours05.sh` is launched.

## Why

The comparison table has a hole exactly where the conclusion is most fragile. Our rule beats plain SGD at 500k by 2.24 pp
(22.05 vs 19.81) - and that 22.05 was measured at `--opt-lr 1.0`, the setting that costs about **2.2 pp** at every rung where
it has been tested (4M +2.32, 8M +2.12, 16M +2.18). So the 500k column compares our *handicapped* setting against SGD's.

If our rule at 0.5 gains anything like the same 2.2 pp, the 500k advantage grows from 2.24 to ~4.4 pp, and the crossing argument
("ours wins only at the smallest rung, by 2.24") becomes a much stronger small-data claim. If it gains nothing, then the step
effect is rung-dependent and the +2.2 pp "constant handicap" story needs narrowing. Cost: 500k x 3 epochs with our rule is small
- the 4M arms took 28 min, so this is roughly 3-5 min.

## Predictions

B1  **LANDS ABOVE 22.05** (strict): predicted **23.0 - 25.5**, i.e. +1 to +3.5 pp over our own 1.0 arm, consistent with the
    +2.2 pp handicap seen elsewhere.
    FALSIFIER: at or below 22.05 means the step effect does not appear at the smallest rung - which would make it a 4M-and-up
    phenomenon rather than a constant, and every "constant across rungs four times apart" sentence needs a lower bound.

B2  **concepts stay 36/36** - our 1.0 arm already has all 36 here, so this is a check for a regression, not a gain.

B3  **ppl below 140.27** (our 1.0 arm's figure at this rung).

B4  0 agreement-step / 0 gate-step lines, METHOD ours, and the log's own step-rule line naming 0.5 (not 1.0) - the guard that
    caught a wrong-lr arm being graded as the right experiment earlier today.

B5  **the 500k gap to SGD stays >= 3 pp** if B1 passes: our best here versus SGD's 19.81 at lr 0.4 (and whatever the queued
    lr-0.8 probe gives). This is the claim that matters - not the number, but whether our rule's one advantage is an artefact of
    comparing our worse setting to theirs.

## Limits

* One seed; 500k is the noisiest rung in the project (3.07 pp spread at 200k), so a single arm cannot price the effect.
* It does not test 2M at 0.5, which is the other empty cell; if B1 passes, that becomes the obvious follow-up.
* Gates off, d=256.
