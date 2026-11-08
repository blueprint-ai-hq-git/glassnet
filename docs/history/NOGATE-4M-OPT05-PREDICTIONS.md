# 4M at the smaller step: does the 2.18 pp the ladder never had show up at a cheap rung? (predictions, before the run)

2026-11-08 16:1x IST, written before `lens/scripts/run_datascale_4m_nogate_opt05.sh` is launched.

## Why

Two facts from today, both measured:

* Every published gates-off level was produced at `--opt-lr 1.0`: 22.05 / 23.12 / 23.74 / 23.92 / 24.51 / 24.58.
* At 16M, halving the step to `0.5` bought **+2.18 pp** and 12.78 of perplexity (`docs/history/NOGATE-16M-OPT05-RESULT.md`).

If that effect is a property of the step size at this *scale*, the ladder's absolute levels are all depressed by something
like it, and the cheapest place to price it is the rung the ladder actually leans on: 4M, three epochs, ~25 min ungated
(existing value 23.74%).

## Predictions

W1  **THE EFFECT TRANSFERS.** VAL > 23.74% by more than 1.0 pp, i.e. lands **24.8 - 26.5%**.
    FALSIFIER: inside 23.24 - 24.74 (within +-1.0 of the 1.0 arm) means the step effect is *scale-dependent* - it bites at
    16M's 187,500 updates and not at 4M's 46,875. That would be a sharper finding than a level shift, and it would leave
    the ladder's rungs healthy while explaining the 16M gap.

W2  ppl < 95.99 (the 1.0 arm's value) - the step effect showed up in perplexity at 16M, so it should here too.

W3  0 agreement-step / 0 gate-step lines, METHOD = OURS STEP RULE.

W4  concepts >= 36.

W5  ep3 >= ep2 - explicitly predicted, because C4 failed at 16M when accuracy plateaued while perplexity kept falling. If
    accuracy is still climbing at 4M with the smaller step, the plateau is a function of update count, not of the rule.

## What this arm cannot settle

* One seed; this rule's spread is 1.89 pp, so a 1.0-2.0 pp effect is borderline. W1's threshold is set at 1.0 pp for that
  reason, and a result inside the band will be reported as "not distinguishable from seed noise at this rung", not as a
  confirmed null.
* It does not re-run 500k, 2M or 8M; if W1 passes, the ladder's levels are probably depressed everywhere and saying by how
  much at each rung needs its own arm.
* It does not touch the gates or the width.
