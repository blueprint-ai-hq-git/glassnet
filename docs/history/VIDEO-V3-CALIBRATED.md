# VIDEO line, third pass: calibrated concepts buy accuracy, not names

**Date:** 2026-12-10 · **Script:** `lens/scripts/train_video3.py` · **Log:** `lens/runs/video/video_v3_log.json`

## What changed from v2

v2's failures were **definition failures**: `has_motion` was true on 93.0% of windows and `has_vertical_edges` on 0.3%,
so those neurons had nothing to separate. v3 fixes the definitions mechanically instead of tuning them: every concept is
built from a **continuous measurement** (brightness, contrast, frame difference, centroid shift, edge energy, mirror
difference, mass distribution) and its **threshold is set on TRAIN to put support near 50%**, with a refusal band of
0.20–0.80. All 11 candidates landed inside the band and were kept:

```
is_bright 0.500 · has_high_contrast 0.500 · has_motion 0.500 · moves_right 0.444 · moves_up 0.470
moves_fast 0.500 · has_vertical_edges 0.490 · has_horizontal_edges 0.519 · left_right_symmetric 0.493
occupies_top 0.493 · is_centred 0.493
```

The pre-gate flagged one collinear pair — `is_bright` vs `has_high_contrast` at |r| = 0.611 — and **it was kept anyway**.
That is a defect in this run, not a decision: the gate prints a block and the script does not drop the pair. It is the most
likely cause of the naming failure below, and it is the first thing to fix next.

## Result

```
readable, 11 named concepts      80.05%   (v2 was 77.00%)   5,315 parameters
plain, matched budget (h=2)      10.40%                     4,736 parameters   <- cannot learn at all
plain, large budget (h=24)       82.55%                    56,722 parameters   <- beats readable by 2.50
chance                           10.00%
```

**Three honest readings of that table:**

1. **Fixing the concept definitions bought +3.05 accuracy points** (77.00 → 80.05). That part worked and is not in doubt.
2. **"Readable wins on equal parameters" is true but trivial here**: a plain net small enough to match our budget
   (4,736 params, 2 hidden units) sits at chance forever. Matching parameter count is not the same as matching capacity, and
   quoting the 10.4% as a win would be dishonest.
3. **The fair fight is the large plain model, and it wins by 2.50 points** (82.55 vs 80.05) with 10.7× the parameters.
   So on video, transparent is *competitive but not ahead*. That is the number to carry forward.

## The naming audit is the real finding

```
ESTABLISHED   has_horizontal_edges   0.877  (margin +0.259)
ESTABLISHED   occupies_top           0.893  (margin +0.130)
FAILED        is_bright              0.722  (best-other has_high_contrast 0.657)
FAILED        has_high_contrast      0.750  (best-other is_bright 0.831)   <- the twin
FAILED        has_motion             0.699  (best-other has_high_contrast 0.774)
FAILED        moves_right            0.761  (margin +0.050)
FAILED        moves_up               0.745  (margin +0.089)
FAILED        moves_fast             0.636  (margin +0.043)
FAILED        has_vertical_edges     0.808  (margin +0.084)
FAILED        left_right_symmetric   0.558  (best-other has_horizontal_edges 0.673)
FAILED        is_centred             0.785  (margin +0.044)
```

**2 of 11.** Worse than v2's 3 of 10, and the reason is visible in the table: the neurons fire on **each other's** labels.
`has_high_contrast` scores 0.831 against `is_bright`'s label — the neuron named after contrast is a brightness detector.
That is exactly the "secretly detects something else" failure the project exists to catch, caught here by its own test.

So: **calibrating thresholds fixed the accuracy problem and did nothing for the naming problem.** The naming problem is
**collinearity between concepts**, not threshold choice. Two concepts whose formulas correlate at 0.61 cannot be separated
by two neurons unless the concept layer is pushed to decorrelate them.

## Next, in order (one knob at a time)

1. **Drop the collinear twin** (`is_bright`, keeping `has_high_contrast`) and re-audit — the cheapest possible test of the
   collinearity explanation. Prediction: `has_high_contrast` becomes established once its twin is gone.
2. **Decorrelation penalty on the concept layer** (penalise correlation between concept activations) if dropping the twin is
   not enough.
3. Then re-run the audit and only then quote a name count.

## Verified, not asserted

`explain()` still reproduces every logit from its concept terms to arithmetic precision, and the calibrated thresholds are
stored in the log beside each concept, so every name in this document can be recomputed from `lens/runs/video/video_v3_log.json`.
