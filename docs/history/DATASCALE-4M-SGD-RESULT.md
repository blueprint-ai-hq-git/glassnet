# 4M plain SGD: 26.51% - SGD has already overtaken our rule at 4M, and it is 2.5x faster

`DATASCALE-4M-SGD.txt`, finished 20:36:20, exit 0, three full epochs, `METHOD: standard` in the log's own header.

    4M windows, gates off, seed 0, 3 epochs, plain SGD (lr 0.4 -> 0.2), d=256
    VAL    26.51%      ppl 110.50      concepts 36/36
    wall time 11 min 18 s for 3 epochs, single arm, load ~3.0

## T1-T5

| # | prediction | result | verdict |
|---|---|---|---|
| T1 | lands 22.5 - 25.5, **strictly below** our rule's 26.00 | **26.51%** | **FAIL** - above even our best |
| T2 | above its own 500k figure (19.81) | 26.51 | **PASS** |
| T3 | ppl < 96.0 | **110.50** | **FAIL** - accuracy up, calibration much worse |
| T4 | 0 gate lines, METHOD standard | 0 / standard | **PASS** |
| T5 | concepts >= 36 | 36/36 | **PASS** |

## What T1's failure means

I predicted the crossing would sit above 4M, so that our rule still won at this rung. It does not. The measured ordering is now:

    500k    our rule 22.05%   plain SGD 19.81%     ours +2.24 pp
    4M      our rule 23.97% (opt-lr 1.0, 3-seed mean)
            our rule 26.00% (opt-lr 0.5, 3-seed mean)
            plain SGD 26.51%   -> SGD +2.54 pp over our 1.0 arm, +0.51 pp over our best
    16M     our rule 24.58% (1.0) / 26.76% (0.5)   plain SGD 28.30%   -> SGD +3.72 / +1.54 pp

So **plain SGD overtakes our step rule somewhere between 500k and 4M** - not between 4M and 16M as I predicted - and the gap then
widens with data. That reclassifies the earlier finding: our rule's advantage is a **small-data** effect that is gone by 4M, and
the honest summary of the rule comparison changes from "ours wins, until it reverses at 16M" to "ours wins only at the smallest
rung measured, and loses from 4M onward".

**The 0.51 pp margin over our best is inside this project's seed noise** (1.89 pp rule-wide; 0.26 pp measured at 4M with three
seeds). So the defensible statement is not "SGD beats ours at 4M" - it is **"SGD is at least level with our best at 4M, having
taken a third of the compute"**, and the clear, seed-proof losses for our rule are at 16M.

## The speed number, which is not noise

**11 min 18 s** (20:25:02 -> 20:36:20) for three epochs, against **28 min 23 s** and **28 min 20 s** for the two 4M arms under our
rule at the same rung, back to back earlier this evening (`DATASCALE-4M-OPT05-SEEDS.txt:1`, `:152`, `:303`) — **2.51x**. Both
were run at low load (3.0-4.5), so this is not a contention artefact. That is a separate, robust finding: the relgrad step rule
costs two and a half times the compute per epoch at this rung and buys nothing measurable there.

## Calibration, the other side of the trade

ppl **110.50** against 85.60-86.02 for our rule at the same rung. So SGD is better on argmax accuracy and much worse on
perplexity. Both numbers are real; quoting only the accuracy would misrepresent the arm, and quoting only ppl would misrepresent
it too. Same trade-off shape showed up at `--opt-lr 0.25` (higher accuracy, worse ppl than 0.5), which suggests it is a property
of a big step on this architecture rather than a fluke of one arm.

## Next

The crossing is now bracketed by 500k (ours wins) and 4M (SGD level or better), so the next arm is **2M plain SGD** - about
10 minutes at this speed - with the same field-by-field comparability check. Prediction written before launch.

## Limits

* One seed, 4M, seed 0; the 0.51 pp margin is inside noise and is reported as such.
* The 2.51x is measured arm-to-arm at similar load tonight, not a controlled benchmark; a different rung or load may shift it.
* Gates off, width d=256. This is a different optimiser from the ladder table and is filed separately.
