# 8M plain SGD: 27.58% - the last hole filled, and the rule gap is a smooth monotone

`DATASCALE-8M-SGD.txt`, finished 11:18:30, exit 0, three epochs, `METHOD: standard`, lr 0.4 -> 0.2.

    8M windows, gates off, seed 0, 3 epochs, plain SGD
    VAL    27.58%      ppl 93.68      concepts 36/36
    our rule at the same rung: 24.51% (opt-lr 1.0) / 26.63% (0.5)
    path   26.12 (114.70) -> 26.95 (100.08) -> 27.58 (93.68)

## F1-F5

| # | prediction | result | verdict |
|---|---|---|---|
| F1 | lands 27.0-28.2, between 4M (26.51) and 16M (28.30) | **27.58%** | **PASS** |
| F2 | strictly beats our best here (26.63) | +0.95 pp | **PASS** |
| F3 | ppl between 80.15 and 110.50 | 93.68 | **PASS** |
| F4 | 0 gate lines, METHOD standard, lr 0.4 | 0 / standard / 0.4 | **PASS** |
| F5 | concepts 36/36 | 36/36 | **PASS** |

## The rule comparison is now complete at five rungs, and the gap is a smooth monotone

Matched settings (our 0.5 arm against SGD's default):

    500k    ours 22.97    SGD 19.81    ours +3.16
    2M      ours 24.81    SGD 25.10    -0.29
    4M      ours 26.00    SGD 26.51    -0.51
    8M      ours 26.63    SGD 27.58    -0.95
    16M     ours 26.76    SGD 28.30    -1.54

Five rungs, one configuration change, and the difference moves **monotonically** from +3.16 to -1.54. That is a much stronger
statement than any single rung: our step rule's advantage is a small-data effect that decays smoothly and is gone by 2M, and the
loss grows steadily after that. The crossing sits between 500k and 2M at matched settings.

It also retires a sentence I wrote yesterday: "our rule wins at 500k, is level at 2M-4M, and loses at 16M" implied a step change
at some rung. The data say there is no step - just a straight decline in relative performance as data grows.

## What this does not say

* Our rule is not "worse"; it is worse **per unit of data at this architecture**, while costing ~2.5x the compute per epoch.
* Single seed per cell. The -0.29 and -0.51 cells are inside one-seed noise individually; it is the *monotone across five rungs*
  that carries the claim, not any one difference.
* Both rules were measured at 3 epochs except the 16M SGD six-epoch arm (28.61, which replaces 28.30 in the ladder table but is
  excluded from the matched-step list above because the epoch count differs).
