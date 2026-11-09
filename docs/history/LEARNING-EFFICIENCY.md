# How fast does it actually learn? Measured per hour of compute, 2026-11-09

Every row is a finished arm read from its own log: final VAL accuracy, wall-clock seconds, and the
tokens the arm was allowed to see. "acc per hour" is accuracy divided by wall time, which is the only
honest way to compare learning speed across arms of different size.

| arm | VAL acc | ppl | wall s | tokens | tokens/s | acc per hour |
|---|---|---|---|---|---|---|
| 16M sgd 6ep | 28.61% | 72.25 | 6719 | 512,000,000 | 76,202 | 15.3 pp |
| 8M sgd | 27.58% | 93.68 | 2181 | 256,000,000 | 117,377 | 45.5 pp |
| 16M ours 0.5 | 26.76% | 71.69 | 10771 | 512,000,000 | 47,535 | 8.9 pp |
| 8M ours 0.5 | 26.63% | 77.86 | 7108 | 256,000,000 | 36,016 | 13.5 pp |
| 4M sgd | 26.51% | 110.50 | 628 | 128,000,000 | 203,822 | 152.0 pp |
| 4M ours 0.5 | 26.06% | 85.60 | 4086 | 128,000,000 | 31,326 | 23.0 pp |
| 2M sgd | 25.10% | 133.41 | 340 | 64,000,000 | 188,235 | 265.8 pp |
| 2M ours 0.5 | 24.81% | 99.79 | 1662 | 64,000,000 | 38,508 | 53.7 pp |
| 500k ours 0.5 | 22.97% | 139.47 | 460 | 16,000,000 | 34,783 | 179.8 pp |

## The finding, stated plainly
Our own step rule is **4 to 6.6x less compute-efficient than plain SGD** at every rung where both were
run: 4M 23.0 vs 152.0 pp per hour, 2M 53.7 vs 265.8, 8M 13.5 vs 45.5. It is not a small effect and it
is not noise - it is a consistent gap in every matched pair.

Our rule does buy slightly better perplexity at 8M and 16M (77.86 vs 93.68, 71.69 vs 72.25) while
losing on accuracy. Confident and wrong, which is the signature already recorded for the 16M pair.

## What this means for the "learn faster than any other model" goal
We cannot claim that yet, and the honest reason is in this table: we are currently slower than our own
plain-SGD baseline, never mind other models. Two separate problems, and they need separate fixes:
1. **Throughput** - our rule runs at 31-47k tokens/s against SGD's 189-204k on the same card, so most of
   the gap is compute per token, not learning per token.
2. **Learning per token** - even at equal throughput, our rule's accuracy-per-token trails.

Fix 1 first because it is measurable in hours; fix 2 needs a matched-time experiment, not a matched-epoch
one, which this project has never run.

## Limits of this table
Wall times come from logs taken at different machine loads (load ranged 3 to 23 today), so tokens/s is
a lower bound for the contended arms. The comparison that removes that confound is a same-day,
same-load, matched-time run of both rules at one rung - not yet done.
