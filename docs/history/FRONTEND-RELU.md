# Front-end non-linearity: one ReLU buys a name, costs three accuracy points

> **CORRECTION, later the same day (ten paired seeds): the headline of this page does not hold.** The 0.628 -> 0.690 gain on has_motion is one seed against one seed: over seeds 0-9 the linear front-end averages 0.701 (sd 0.072) and the ReLU arm 0.679 (sd 0.093), a paired difference of -0.022 (standard error 0.020), lower in 7 of 10 seeds. The accuracy cost is real but is 1.19 points (standard error 0.50), not 3.07. See VIDEO-NAMES-TEN-SEEDS.md.

**Date:** 2026-12-11 · **Change:** one variable (`patch_relu`, a flag that existed in the code and had never been run) ·
**Logs:** `lens/runs/video/REAL-BENCH-PRELU-LOG.txt`, `REAL-VIDEO-BENCHMARK-perdomain-prelu.json`

## Why this arm

Two repairs had already been refuted on the same task — per-concept input routing (accuracy 76.15% -> 67.69%) and a
decorrelation penalty (accuracy flat, names 3/8 -> 1/8). Both attacked the concept layer. But the conditional audit showed the
neurons **do** keep their own concept's signal when a correlated neighbour is held out (0.62-0.93); the weak members were
specifically the **motion** names. That points at the front-end: with no non-linearity between the patch projection and the
concept layer, every concept neuron sees a **linear** function of the pixels, so motion and edges cannot be separated there.

`patch_relu` inserts exactly one ReLU between the patch projection and the concept layer. It has existed in `vision.py` for
weeks, documented as "the cheapest test of whether the names failure is linearity", and had **never been run**.

## Result

```
                              balanced acc      names (margin)   names (conditional)
baseline (linear front-end)      76.15%             3 / 8              5 / 8
+ one ReLU in the front-end      73.08%  -3.07       3 / 8              6 / 8
```

Per concept, under the conditional audit:

```
concept                 own AUROC   conditional   drop      before -> after
is_bright                 0.991      untestable     -       no        no
has_high_contrast         0.972       0.867       0.105     EST       EST
has_motion                0.828       0.690       0.138     no        EST  <-- fixed
has_vertical_edges        0.850       0.614       0.236     no        no
has_horizontal_edges      0.949       0.871       0.078     EST       EST
left_right_symmetric      0.907       0.832       0.075     EST       EST
occupies_top              0.937       0.923       0.014     EST       EST
is_centred                0.924       0.940      -0.016     EST       EST
```

## What happened, and what it means

**The prediction was right where it was specific.** The linearity was the reason `has_motion` could not name itself, and one
ReLU fixes exactly that concept: conditional AUROC 0.628 -> 0.690, and it crosses the establishment bar. The description of
the cause in the code was correct.

**The price is real.** Three accuracy points for one true name. That is the same order as the readability curve measured
earlier on this task (about 1.8 points per name), so transparency is being paid for again, not conjured.

**`has_vertical_edges` survives the fix** (0.614, dropping 0.236) and is now the single worst name. If the pattern holds it
needs its own representation, not a shared one — the natural next arm is a second patch projection at a different scale, so
vertical structure has somewhere to live that is not the same feature the motion concept uses.

## The arms tried today, in one table

```
arm                                   balanced acc     names (margin)   names (conditional)
baseline                                  76.15%            3 / 8              5 / 8
1 per-concept input routing                67.69%            1 / 8            not measured
2 decorrelation penalty lam 0.1            76.15%            1 / 8            not measured
3 one ReLU in the front-end                73.08%            3 / 8              6 / 8
```

Arms 1 and 2 are refuted and stay on the record. Arm 3 is the first repair that increases faithfulness, and it does so by
trading accuracy, not by measuring differently. Both audits are reported for every arm because the margin audit is confounded
by the data's own correlation — that confound is documented in `CONCEPT-AUDIT-CONDITIONAL.md` and which audit becomes the
standard remains the owner's decision.
