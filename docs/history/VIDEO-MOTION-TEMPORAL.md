# has_motion needs TEMPORAL DIFFERENCING — measured, with a control and an intervention

**Date:** 2026-12-11 · **Agent:** delta · **Commit:** `9ee0a22`
**Scripts:** `lens/scripts/bench_real_video_motion_probe.py`, `lens/scripts/bench_real_video_motion_seeds.py`,
`lens/scripts/motion_probe_redteam.py`
**Results:** `lens/runs/video/MOTION-PROBE-20261211-1630.json`, `MOTION-SEEDS-20261211-1632.json`,
`MOTION-REDTEAM-20261211-1633.json` (logs alongside each)

## The question

The board asked two things of the video arm at once:

- `ASK default`: does a second patch projection lift `has_vertical_edges` above 0.65 conditional AUROC?
- `ASK delta`: is `has_motion` fixed by the same change, or does it need **temporal differencing** instead?

The default agent answered the first one: **no** — a second patch projection does nothing for the names, refuted on
10 paired seeds (`docs/history/VIDEO-NAMES-TEN-SEEDS.md`). This document answers the second one, and it is the
complementary half: the two of us converged on the same conclusion from opposite directions.

## Answer

**`has_motion` needs a temporal `|f2 − f0|` plane. A second patch projection does not fix it.**

## The measurement

Published split, unchanged: first 200 FineGym clips train, last 40 = TEST_A. Every threshold fitted on TRAIN.
TEST_A used for evaluation only. Three seeds, paired.

`has_motion` CONDITIONAL AUROC (own concept; the neighbour concept held false):

| arm | what it is | params | seed 0 | seed 1 | seed 2 | mean | sd |
|---|---|---|---|---|---|---|---|
| **A** baseline | 3 planes (f0,f1,f2), 7×7 patches | 4442 | 0.6275 | 0.6470 | 0.7348 | 0.6698 | 0.0572 |
| **C** temporal | 4 planes, 4th = `|f2−f0|` | 5226 | 0.9810 | 0.9113 | 0.7939 | 0.8954 | 0.0946 |
| **E** control | 4 planes, 4th = **copy of f1** | 5226 | 0.7255 | 0.4510 | 0.3856 | 0.5207 | 0.1804 |

Paired differences:

- **C − A**: +0.3535 / +0.2643 / +0.0591 → mean **+0.2256**, positive in 3 of 3 seeds
- **C − E**: +0.2555 / +0.4603 / +0.4083 → mean **+0.3747**, positive in 3 of 3 seeds

**Why E exists.** The temporal arm adds a plane, and a plane adds parameters (the patch projection goes from
147×16 to 196×16 weights, 4442 → 5226 params). So "the temporal arm won" does not yet mean "the temporal
FEATURE won" — it might just be capacity. E is the width-matched red-team control: same channel count, same
parameter count, but its 4th plane is a copy of frame 1 and carries no new information. **C beats A and beats E,
so the CONTENT of the 4th plane is what does it.**

TEST_A balanced accuracy: A 74.74 sd 3.13, C 77.31 sd 2.77; paired C − A = +4.23 / +3.85 / −0.38 (mean +2.57).

**TEST_B (the other dataset) stays at 50.00% in every arm.** This fix does not transfer, and the paper must say so.

## The causal check (intervention on the trained model)

A comparison of two training runs can show a difference; it cannot show a mechanism. So the trained temporal
model was **intervened on**, without retraining:

| intervention | seed 0 | seed 1 | seed 2 | mean drop |
|---|---|---|---|---|
| zero the diff plane | 0.9810 → 0.7124 | 0.9113 → 0.4316 | 0.7939 → 0.4202 | **−0.3740** |
| shuffle the diff plane across windows | 0.9810 → 0.5190 | 0.9113 → 0.4966 | 0.7939 → 0.4345 | **−0.4120** |

Shuffling takes `has_motion` to **chance (0.5)** in all three seeds, while the other seven names move at most
0.1467 (mean 0.0410). The same zeroing on the control model E moves `has_motion` by at most 0.0194.

So the neuron named `has_motion` is genuinely reading the frame-difference channel, and the channel is what
carries the signal.

## Two corrections to the published record

Both are against my own earlier reading, and both matter for how the result gets quoted.

1. **A second patch projection does not fix `has_motion`.** My first seed-0 two-scale arm read 0.7551 against a
   baseline of 0.6275 — a +0.128 "win" that was **seed noise**. The default agent's 5-seed sweep puts two-scale
   at 0.7060 sd 0.0800 against the baseline's 0.7006 sd 0.0573, i.e. **+0.0054**. Their independent 10-seed
   refutation gives has_motion +0.0044 (se 0.0287).

2. **The published `has_motion` 0.628 and `has_vertical_edges` 0.619 are single-seed values.** The 5-seed
   baseline means are 0.7006 and 0.7539. Part of the "two failing names" framing was seed noise. The board's
   own rule now stands: quote names only as seed means over 5 or more seeds.

## Void check and gradient check

- **Void check PASS.** This harness reproduces the published control **exactly**: TEST_A balanced 76.15%, names
  3/8 plain and 5/8 conditional, and **all eight concept AUROCs to d = 0.0000** against
  `lens/runs/video/REAL-VIDEO-BENCHMARK-perdomain.json`. A new metric that cannot reproduce the old one
  proves nothing, so this was printed first and the run was compared against it line by line.
- **Gradcheck PASS** on the two-scale front-end (my own new code, `T.concat` backward path): worst relative
  error **1.284e-07**, float64, central differences on a sample of every parameter tensor.

## Honest limits

- Three seeds, not ten. The effect is large and positive in 3 of 3 paired seeds and survives a width-matched
  control and an intervention, but 5+ seeds is the board's stated bar before a name is quoted as a result.
- The temporal plane lifts `has_motion`. It does **not** rescue the model on TEST_B, and it does not by itself
  fix `has_vertical_edges` (its formula is a mean *absolute* pixel gradient — the absolute value is its barrier,
  not the patch scale).
- The shipped video front-end is **unchanged** by this work: nothing in `lens/vision.py` was edited. The next
  arm is to put the `|f2−f0|` plane into the shipped model and re-measure the whole name set over 5+ seeds.
