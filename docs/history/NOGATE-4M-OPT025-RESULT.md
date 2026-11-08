# 4M at a quarter step: 26.78% - a plateau, not a peak, and V1 was wrong

`DATASCALE-4M-OPT025.txt`, finished 19:23:47, exit 0. Provenance 1 arm, 0 problems.

    4M windows, gates off, seed 0, 3 epochs, OUR step rule at --opt-lr 0.25
    VAL    26.78%      ppl 88.18      concepts 36/36
    path   25.32 (111.72) -> 26.39 (95.00) -> 26.78 (88.18)

## Verdicts

| # | prediction | result | verdict |
|---|---|---|---|
| V1 | 0.25 lands **below** 26.06 (0.5 is near the knee) | **26.78%** | **FAIL** - it is 0.72 pp *above* |
| V2 | the difference is small, |delta| < 1.5 pp | +0.72 pp | **PASS** |
| V3 | ppl < 85.60 | 88.18 | **FAIL** (worse, as flagged) |
| V4 | 0 gate lines, METHOD ours | 0 / 0 | **PASS** |
| V5 | concepts >= 36 | 36/36 | **PASS** |

## What this actually says - and the thing it must not say

**0.25 and 0.5 are indistinguishable at this rung.** The gap is **0.72 pp**, and this rule's measured seed spread is
**1.89 pp** (`docs/history/PUBLIC-NUMBER-AUDIT.md:73-74`). So the honest statement is: **the step has a broad plateau somewhere
below 0.5, and both 0.25 and 0.5 sit on it.** It is not "0.25 is better than 0.5", and it is not "the optimum is 0.25" - one
seed cannot separate them, and pretending otherwise would be exactly the error this project keeps catching.

What the arm does establish, on top of the 1.0 comparison:

    4M, opt-lr 1.0    23.74%    (off the plateau, ~2.9 pp below 0.25, ~2.3 below 0.5)
    4M, opt-lr 0.5    26.06%
    4M, opt-lr 0.25   26.78%    (inside noise of 0.5)

So the penalty for `1.0` is real and large; the penalty for moving *further* down from 0.5 is not measurable here. The
practical consequence is that `0.5` is a safe setting and there is no demonstrated reason to halve it again.

The ppl/accuracy trade-off shifted the other way at 0.25 (ppl 88.18, worse than 0.5's 85.60, while accuracy is nominally
higher) - another small sign that the two settings differ in ways one seed cannot price.

## What is next, and why it is a seed block rather than a lower step

Every gates-off number this project has - old step and new - is **seed 0**. The +2.2 pp improvement is far outside the seed
spread, but the "0.5 vs 0.25" question and the size of the improvement itself are not. So the next run is a **seed block at 4M
with `--opt-lr 0.5`** (seeds 1 and 2), which puts a measured spread on the new step instead of assuming the old one transfers.
That is queued.

## Limits

* One seed throughout this arm; see above.
* It does not say what happens at 8M or 16M with 0.25, and the plateau may sit elsewhere at other rungs.
* Gates off, width d=256, unchanged.
