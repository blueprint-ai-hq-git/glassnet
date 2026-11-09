# 8M plain SGD: the one rung where our rule is measured and the winning one is not (predictions, before the run)

2026-11-09 10:45 IST, written before `lens/scripts/run_datascale_8m_sgd.sh` is launched.

## Why

The rule table now has both rules at 500k, 2M, 4M and 16M - and **nothing at 8M**, which is the rung where our rule gained the
most per doubling (+0.77 pp from 4M). Every rung around it says plain SGD is ahead or level:

    4M     ours 26.00 (0.5)   SGD 26.51    level
    16M    ours 26.76 (0.5)   SGD 28.30    SGD +1.54

So this arm fills the middle of the curve and tests whether the SGD advantage is monotone in data or jumps at the top rung. Cost at
SGD's measured speed: 8M x 3 epochs, roughly 20-25 min.

## Predictions

F1  **LANDS BETWEEN ITS OWN NEIGHBOURS**: 4M 26.51 -> **27.0-28.2** -> 16M 28.30.
    FALSIFIER: above 28.30 means the 16M arm was undertrained (it is 3 epochs like this one, so that would be odd); below 26.51
    means SGD is non-monotone in data, which nothing has suggested.

F2  **BEATS OUR RULE'S BEST AT THIS RUNG (26.63)** strictly.
    FALSIFIER: at or below 26.63 means the SGD advantage disappears at 8M and the 4M/16M results are the two ends of a dip - which
    would make "SGD wins above 4M" false in the middle.

F3  ppl **between 80.15 and 110.50** (its 16M and 4M figures; SGD's ppl falls monotonically with data so far).

F4  0 agreement-step / 0 gate-step lines, METHOD standard, lr 0.4 -> 0.2.

F5  concepts 36/36.

## Limits

* One seed; this arm fills a cell, it does not price either rule's spread.
* It does not test 8M for our rule at 0.5 (measured: 26.63) beyond the comparison F2.
* Gates off, d=256, 3 epochs.
