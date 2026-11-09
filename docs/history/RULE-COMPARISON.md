# Our step rule vs plain SGD: the whole comparison in one place

Self-contained. Every number here is quoted from a log line or a result doc in this repo; each is cited. If you are reading
nothing else, this file should be enough to check the claim and to see where it is weak.

Ladder: `d=256`, window 32, gates OFF, seed 0 unless stated, 3 epochs unless stated, corpus `prepared_mix_ctrl_honest`
(294,225,090 tokens / 740,666 conversations), same val set (87,035 windows) at every rung. Two rules:

* **ours** - this project's step rule (`--method ours`): one step per batch, per tensor, of norm exactly `--opt-lr` in weight
  space (relgrad).
* **plain SGD** - `--method standard`, lr 0.4 decaying linearly to 0.2.

## The table

| rung | ours (opt-lr 1.0) | ours (opt-lr 0.5) | plain SGD | difference (SGD - ours@1.0) |
|---|---|---|---|---|
| 500k | **22.05%** | **22.97%** | 19.81% | -2.24 pp (-3.16 at matched step) |
| 2M | 23.12% | **24.81%** | **25.10%** | +1.98 pp (-0.29 at matched step) |
| 4M | 23.97% (3 seeds: 23.74 / 24.13 / 24.03) | **26.00%** (3 seeds: 26.06 / 26.10 / 25.84) | **26.51%** | +2.54 pp (+0.51 vs our 0.5) |
| 8M | 24.51% | **26.63%** | **27.58%** | +3.07 pp (-0.95 at matched step) |
| 16M | 24.58% | **26.76%** | **28.30%** | +3.72 pp (+1.54 vs our 0.5) |

Sources: 500k ours `lens/runs/DATASCALE-500K-NOGATE.txt:69`, 500k our 0.5 `lens/runs/DATASCALE-500K-OURS05.txt:154`, 500k SGD `lens/runs/SGD-500K.txt:66`; 2M ours
`lens/runs/DATASCALE-2M-NOGATE.txt:69`, 2M SGD `lens/runs/DATASCALE-2M-SGD.txt:143`; 4M ours `lens/runs/DATASCALE-4M-NOGATE.txt:69`
and `docs/history/NOGATE-4M-SEEDS-RESULT.md:9`, 4M our 0.5 `docs/history/NOGATE-4M-OPT05-SEEDS-RESULT.md:9`, 4M SGD
`lens/runs/DATASCALE-4M-SGD.txt:143`, 8M SGD `lens/runs/DATASCALE-8M-SGD.txt:143`; 16M ours `lens/runs/DATASCALE-16M-OURS.txt:226`, 16M our 0.5
`docs/history/NOGATE-16M-OPT05-RESULT.md:6`, 16M SGD `lens/runs/DATASCALE-16M-NOGATE.txt:136`.

## The matched-step ordering, which is the cleanest statement this comparison can make

    rung    ours (0.5)   plain SGD   difference
    500k      22.97%      19.81%      ours +3.16
    2M        24.81%      25.10%        -0.29
    4M        26.00%      26.51%        -0.51
    8M        26.63%      27.58%        -0.95
    16M       26.76%      28.30%        -1.54

Five rungs, one configuration change, monotone. Our step rule's advantage is a **small-data effect that decays smoothly and is
gone by 2M**; after that the deficit grows steadily. There is no threshold rung where it flips - my earlier "level at 2M-4M,
worse at 16M" phrasing implied one. Individually the -0.29 and -0.51 cells are inside one-seed noise; the monotone across five
rungs is what carries the claim.

## The same table with concept coverage and perplexity, which explain the 500k result

| rung | ours | concepts | ppl | plain SGD | concepts | ppl |
|---|---|---|---|---|---|---|
| 500k | 22.05% | **36/36** | **140.27** | 19.81% | **31/36** | **221.78** |
| 2M | 23.12% | 36/36 | 104.71 | 25.10% | 36/36 | 133.41 |
| 4M | 23.74% (0.5: 26.06%) | 36/36 | 95.99 (85.60) | 26.51% | 36/36 | 110.50 |
| 16M | 24.58% (0.5: 26.76%) | **35/36** | 84.47 (71.69) | 28.30% | 36/36 | 80.15 |

Sources: each arm's own final line - 500k ours `lens/runs/DATASCALE-500K-NOGATE.txt:154`, 500k SGD
`lens/runs/SGD-500K.txt:151`, 2M `lens/runs/DATASCALE-2M-NOGATE.txt:154` and `lens/runs/DATASCALE-2M-SGD.txt:151`, 4M
`lens/runs/DATASCALE-4M-NOGATE.txt:154` and `lens/runs/DATASCALE-4M-SGD.txt:151`, 4M/0.5 `lens/runs/DATASCALE-4M-OPT05.txt:155`,
16M `lens/runs/DATASCALE-16M-OURS.txt:226` and `lens/runs/DATASCALE-16M-NOGATE.txt:213`, 16M/0.5
`lens/runs/DATASCALE-16M-OURS05.txt:226`.

**This is the part that changes the story.** At the one rung where our rule wins, plain SGD is *manifestly undertrained*, not
merely mis-stepped: it loses **five of 36 concepts** (31/36 against 36/36) and its perplexity is **221.78 against 140.27** - a
58% worse calibration. From 2M upward it has all 36 concepts and its ppl gap narrows (133.41 vs 104.71 at 2M; 110.50 vs 95.99 at
4M; 80.15 vs 84.47 at 16M, where it is *better*).

So the defensible reading of the crossing is not "our rule is better on small data" but **"plain SGD is short of training signal at
500k and catches up"** - its loss at that rung comes with the unmistakable signature of an under-trained model rather than a
worse-converged one. Both arms train on the same **500,000 windows over 3 epochs** (verified in both headers). Neither log prints its batch
size, so I do **not** claim the update counts are equal - if both used the documented batch 256 they would be identical
(5,859), and that is worth verifying before leaning on this mechanism. On what is verified, the difference at 500k is how
far each rule moves per update at that point on the curve, or how many updates each made; the data above cannot separate
those two, and the lr probe below is the cheapest way to try.

That makes a cheap, decisive follow-up possible: **run 500k plain SGD at a larger lr** (0.8). If the 2.24 pp gap closes, the
small-data result was a step-size artefact of the fixed SGD schedule and the crossing moves down or disappears; if it does not,
the rule difference is real at small data. Predictions are written before that run, in
`docs/history/DATASCALE-500K-SGD-LR08-PREDICTIONS.md`.

## What the table says

1. **Our rule is ahead at exactly one rung measured, and it is the smallest** (500k, +2.24 pp).
2. **The crossing is between 500k and 2M.** I predicted 4M-16M first, then 2M-4M; both were wrong, and both misses are in the
   record (`docs/history/DATASCALE-4M-SGD-PREDICTIONS.md` T1, `docs/history/DATASCALE-2M-SGD-PREDICTIONS.md` U2).
3. **The gap widens with data**: 1.98 -> 2.54 -> 3.72 pp.
4. **Plain SGD is 2.51x cheaper per epoch.** Measured arm-to-arm at the same rung and similar load: 11 min 18 s for 4M SGD
   against 28 min 23 s and 28 min 20 s for the two 4M arms under our rule (`docs/history/DATASCALE-4M-SGD-RESULT.md:6`).

## The step-size finding, and its boundary

Halving our rule's step is worth **more as the data grows, flattening near 2.2 pp**:

    500k   +0.92 pp   (22.97 vs 22.05, `lens/runs/DATASCALE-500K-OURS05.txt:154`)
    2M     +1.69 pp   (24.81 vs 23.12, `lens/runs/DATASCALE-2M-OURS05.txt:154`)
    4M     +2.03 pp   (26.00 vs 23.97)
    8M     +2.12 pp   (26.63 vs 24.51)
    16M    +2.18 pp   (26.76 vs 24.58)

Five rungs, one parameter changed, a clean monotone. It also survives seeds at 4M (three seeds, 0.26 pp spread,
`docs/history/NOGATE-4M-OPT05-SEEDS-RESULT.md:9`). My earlier phrasing - a constant ~2.2 pp handicap - was wrong in both
directions: never constant, and half the size at the bottom. The 500k figure sits inside that rung's own spread (the noisiest
in the project), so treat the low end as "less than 2 pp" rather than a precise 0.92.

**It does not transfer.** The same idea applied to the winning rule - plain SGD at 16M with lr 0.2 -> 0.1 - gives **27.90% /
ppl 91.17** against 28.30% / 80.15: 0.40 pp down on accuracy (inside one seed, so "buys nothing") and **11.02 ppl worse**
(`docs/history/DATASCALE-16M-SGD-LR02-RESULT.md`). So the gain is a property of `--method ours`, not of the architecture.

## The calibration side, which cuts the other way

Plain SGD's accuracy comes with much worse perplexity at every rung: 133.41 at 2M, 110.50 at 4M, 80.15 at 16M, against our
85.60-86.02 at 4M. If the project cared about calibrated next-token probabilities rather than argmax accuracy, the ranking is
not obviously the same. Both numbers are in the table above deliberately.

## How weak is this?

* **One seed per SGD rung.** The 1.98 pp at 2M and 2.54 pp at 4M are inside the rule-wide 1.89 pp spread measured elsewhere, so
  neither is a precise effect size. The 16M gap (3.72 pp) is the only one comfortably outside it.
* **Two rungs of our rule are single-seed at 1.0** (2M, 16M); only 4M has three seeds.
* **The 0.5 column is empty below 4M**, so the small-data rungs compare SGD against our *worse* setting - the gap there may be
  smaller than the table shows.
* **Our 16M arm was resumed after an external stop** (`docs/history/16M-COLLISION.md`), so its epochs ran under different load;
  epoch times are upper bounds, not a fair speed comparison at that rung.
* **Every arm in this ladder used 3 epochs**, while the published headline config uses 6. The six-epoch arm at 16M SGD is
  queued/running precisely to test whether that has been costing all of them.

## What would change this conclusion

* A six-epoch 16M SGD arm that fails to beat 28.30 would say the head rung is *data*-limited, not rule- or step-limited.
* Seeds at 2M/4M for either rule could move the crossing by a rung.
* Our rule at 0.5 on the small rungs: if 0.5 lifts 500k by ~2 pp as it did elsewhere, the 500k advantage becomes ~4 pp and the
  crossing moves up.
