# 2M plain SGD: 25.10% - the crossing is below 2M, and U1 missed by a tenth

`DATASCALE-2M-SGD.txt`, finished 20:45:08, exit 0, three epochs, `METHOD: standard`.

    2M windows, gates off, seed 0, 3 epochs, plain SGD (lr 0.4 -> 0.2), d=256
    VAL    25.10%      ppl 133.41      concepts 36/36
    wall time 7 min 6 s (20:38:02 -> 20:45:08)

## U1-U5

| # | prediction | result | verdict |
|---|---|---|---|
| U1 | lands 22.5 - 25.0% | **25.10%** | **FAIL** by 0.10 pp - at the top edge, outside by a tenth |
| U2 | strictly above our rule's 23.12% (crossing below 2M) | 25.10 > 23.12 | **PASS** |
| U3 | ppl above 96.0 | 133.41 | **PASS** |
| U4 | 0 gate lines, METHOD standard | 0 / standard | **PASS** |
| U5 | concepts >= 36 | 36/36 | **PASS** |

## The bracket, now half as wide

    500k   our rule (1.0) 22.05%   plain SGD 19.81%    ours +2.24
    2M     our rule (1.0) 23.12%   plain SGD 25.10%    SGD  +1.98
    4M     our rule (1.0) 23.97%   plain SGD 26.51%    SGD  +2.54   (our 0.5 arm: 26.00)
    16M    our rule (1.0) 24.58%   plain SGD 28.30%    SGD  +3.72   (our 0.5 arm: 26.76)

So the crossing is **between 500k and 2M** - not between 4M and 16M (my first guess), and not between 2M and 4M (my second). Our
rule's advantage exists at exactly one rung measured, and it is the smallest.

**U1's miss is worth naming precisely**: 25.10% against a 22.5-25.0 band is a 0.10 pp miss. It is reported as FAIL, not "within
noise of the band" - the band was written as a hard interval and a tenth outside it is outside it. That the miss is trivially
small is a fact about the prediction's precision, not a reason to move the boundary.

## What is now established about the two rules

* **SGD is better or level from 2M upward**, at every rung measured, by 1.98 to 3.72 pp.
* **SGD is 2.5x cheaper per epoch** (11 min 18 s vs 28 min 20 s at 4M, similar load).
* **SGD's accuracy comes with substantially worse perplexity** at every rung: 133.41 at 2M, 110.50 at 4M, 80.15 at 16M, against
  our 85.60-86.02 at 4M. Both rules improve their ppl with data, so this is a level difference, not a trend difference.
* Nothing here shows our rule winning beyond 500k. Any sentence in the project that treats the relgrad rule as the better method
  at scale is now contradicted by four rungs of evidence.

## Next

The ladder's best arm is now **16M plain SGD (28.30%)**, and it has never had its learning rate touched. Since halving the step
recovered ~2.2 pp under our rule at every rung, the obvious next probe applies the same idea to the winning rule: **16M SGD at
lr 0.2 -> 0.1** (~45 min). Prediction written before launch.

## Limits

* One seed per SGD rung; the 1.98 pp at 2M is inside the rule-wide spread and is not claimed as a precise effect size.
* Our 2M reference (23.12) is single-seed at the old step; our rule was never run at 2M with 0.5.
* Gates off, d=256.
