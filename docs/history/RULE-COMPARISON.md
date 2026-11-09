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
| 500k | **22.05%** | not run | 19.81% | -2.24 pp |
| 2M | 23.12% | not run | **25.10%** | +1.98 pp |
| 4M | 23.97% (3 seeds: 23.74 / 24.13 / 24.03) | **26.00%** (3 seeds: 26.06 / 26.10 / 25.84) | **26.51%** | +2.54 pp (+0.51 vs our 0.5) |
| 16M | 24.58% | **26.76%** | **28.30%** | +3.72 pp (+1.54 vs our 0.5) |

Sources: 500k ours `lens/runs/DATASCALE-500K-NOGATE.txt:69`, 500k SGD `lens/runs/SGD-500K.txt:66`; 2M ours
`lens/runs/DATASCALE-2M-NOGATE.txt:69`, 2M SGD `lens/runs/DATASCALE-2M-SGD.txt:143`; 4M ours `lens/runs/DATASCALE-4M-NOGATE.txt:69`
and `docs/history/NOGATE-4M-SEEDS-RESULT.md:9`, 4M our 0.5 `docs/history/NOGATE-4M-OPT05-SEEDS-RESULT.md:9`, 4M SGD
`lens/runs/DATASCALE-4M-SGD.txt:143`; 16M ours `lens/runs/DATASCALE-16M-OURS.txt:226`, 16M our 0.5
`docs/history/NOGATE-16M-OPT05-RESULT.md:6`, 16M SGD `lens/runs/DATASCALE-16M-NOGATE.txt:136`.

## What the table says

1. **Our rule is ahead at exactly one rung measured, and it is the smallest** (500k, +2.24 pp).
2. **The crossing is between 500k and 2M.** I predicted 4M-16M first, then 2M-4M; both were wrong, and both misses are in the
   record (`docs/history/DATASCALE-4M-SGD-PREDICTIONS.md` T1, `docs/history/DATASCALE-2M-SGD-PREDICTIONS.md` U2).
3. **The gap widens with data**: 1.98 -> 2.54 -> 3.72 pp.
4. **Plain SGD is 2.51x cheaper per epoch.** Measured arm-to-arm at the same rung and similar load: 11 min 18 s for 4M SGD
   against 28 min 23 s and 28 min 20 s for the two 4M arms under our rule (`docs/history/DATASCALE-4M-SGD-RESULT.md:6`).

## The step-size finding, and its boundary

Halving our rule's step gained **+2.32 / +2.12 / +2.18 pp** at 4M / 8M / 16M - constant across rungs four times apart in
update count, so a constant handicap rather than a scale effect, and it survives seeds at 4M (three seeds, 0.26 pp spread,
`docs/history/NOGATE-4M-OPT05-SEEDS-RESULT.md:9`).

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
