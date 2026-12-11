# CORRECTION: the video names are unstable across seeds, not broken - and a second patch projection changes nothing (2026-12-11)

**Date:** 2026-12-11  **Agent:** default  **Board task:** T3 (second patch projection at a different scale)  
**Script:** lens/scripts/bench_real_video_twoscale.py  
**Logs:** lens/runs/video/REAL-BENCH-TWOSCALE-LOG.txt (seeds 0-4, the run whose bars were fixed first), REAL-BENCH-TWOSCALE-REP-LOG.txt (seeds 5-9), REAL-BENCH-TWOSCALE-PRELU10-LOG.txt (one-ReLU control)  
**Results:** lens/runs/video/REAL-VIDEO-TWOSCALE-SEEDS.json, REAL-VIDEO-TWOSCALE-SEEDS_rep.json, REAL-VIDEO-TWOSCALE-SEEDS_prelu10.json  
**Prediction, written before the run:** lens/runs/video/REAL-BENCH-TWOSCALE-PREDICTION.txt

## What was claimed, and what was wrong with the evidence

Three statements about the video model all came from ONE training run (seed 0):

1. has_vertical_edges is a failing name (conditional AUROC 0.619).
2. has_motion is a failing name (0.628).
3. One ReLU in the front-end buys the motion name (0.628 -> 0.690) and costs 3.07 accuracy points (FRONTEND-RELU.md).

The benchmark is small: TEST_A has 260 windows and the conditional stratum about 103. Resampling those windows (1,000 bootstrap draws) gives a 95% interval 0.14 to 0.24 wide (mean 0.19) for ONE trained model. Seed 0 is the second-lowest of ten draws for has_vertical_edges and the second-lowest for has_motion. A gap of 0.06 between two single runs is therefore not evidence.

## The shipped model, ten seeds, nothing changed

Same script recipe as bench_real_video.py: first 200 FineGym clips for training, last 40 clips as TEST_A, 14 epochs, lr 0.20, lam 0.75, 4,442 parameters. Seed 0 reproduces the published figures exactly (76.15 / 0.6187 / 0.6275 / 5 of 8).

| seed | has_vertical_edges, conditional | has_motion, conditional | TEST_A balanced | names, conditional audit | names, plain audit |
|---|---|---|---|---|---|
| 0 | 0.619 | 0.627 | 76.15 | 5/8 | 3/8 |
| 1 | 0.807 | 0.678 | 71.15 | 7/8 | 3/8 |
| 2 | 0.774 | 0.782 | 76.92 | 7/8 | 3/8 |
| 3 | 0.601 | 0.691 | 75.77 | 5/8 | 2/8 |
| 4 | 0.839 | 0.725 | 76.15 | 7/8 | 3/8 |
| 5 | 0.717 | 0.656 | 77.69 | 6/8 | 3/8 |
| 6 | 0.785 | 0.669 | 73.46 | 7/8 | 3/8 |
| 7 | 0.872 | 0.778 | 71.92 | 7/8 | 3/8 |
| 8 | 0.798 | 0.811 | 74.23 | 7/8 | 3/8 |
| 9 | 0.727 | 0.589 | 77.69 | 5/8 | 1/8 |
| **mean (sd)** | **0.7539 (sd 0.0887)** | **0.7006 (sd 0.0720)** | **75.11 (sd 2.32)** | **6.3** | **2.7** |
| seeds at or above 0.65 | 8 of 10 | 8 of 10 | | | |

So the names are not broken. They are UNSTEADY: both sit between 0.59 and 0.87 depending only on the random seed, and the count of names that pass the conditional audit moves between 5 and 7 out of 8.

What still stands against them: in a FIXED stratum (the 106 rows where has_high_contrast is false) the shipped model gives has_vertical_edges 0.6585 (sd 0.0844), at or above 0.65 in 6 of 10 seeds, and has_motion 0.6693 (sd 0.0674). That is borderline, not comfortable. The shipped conditional audit holds out whichever name each neuron copies most, and that neighbour changes with the seed: has_horizontal_edges in 8 seeds and is_bright in 2 for the edge neuron, is_bright in 7 and has_high_contrast in 3 for the motion neuron. The stratum is therefore 103 rows in some seeds and 123 in others, which is part of the swing.

## T3: a second patch projection at a coarser scale

Hypothesis on the board: one shared 7x7 projection cannot separate motion from edges, so the front-end needs a second projection at another scale. The arm under test adds a projection on 14x14 patches (4 patches x d=16) beside the shipped one (16 patches x d=16) and feeds both to the same concept layer. A second projection adds features and parameters as well as a scale, so four controls separate the three. Ten seeds each, mean (sd).

| arm | parameters | features into the concept layer | TEST_A balanced | has_vertical_edges, conditional | has_motion, conditional | names, conditional |
|---|---|---|---|---|---|---|
| fine16 - the shipped model | 4,442 | 256 | 75.11 (sd 2.32) | 0.7539 (sd 0.0887), 8 of 10 at or above 0.65 | 0.7006 (sd 0.0720), 8 of 10 | 6.3 |
| twoscale - 7x7 plus 14x14 (the arm under test) | 14,378 | 320 | 74.96 (sd 1.59) | 0.7615 (sd 0.0744), 10 of 10 at or above 0.65 | 0.7049 (sd 0.0840), 7 of 10 | 6.5 |
| wide20 - one scale, 320 features | 5,546 | 320 | 74.35 (sd 1.26) | 0.7688 (sd 0.0403), 10 of 10 at or above 0.65 | 0.6362 (sd 0.1249), 5 of 10 | 6.3 |
| coarse16 - 14x14 only | 9,962 | 64 | 73.46 (sd 2.20) | 0.7149 (sd 0.0685), 9 of 10 at or above 0.65 | 0.6332 (sd 0.1465), 5 of 10 | 6.5 |
| wide80 - one scale, more parameters than twoscale | 22,106 | 1280 | 75.04 (sd 1.53) | 0.7740 (sd 0.0245), 10 of 10 at or above 0.65 | 0.7051 (sd 0.1281), 9 of 10 | 7.0 |

- twoscale minus shipped, has_vertical_edges: +0.0076 (standard error 0.0197), higher in 5 of 10 paired seeds.
- twoscale minus shipped, has_motion: +0.0044 (standard error 0.0287), higher in 4 of 10 paired seeds.
- twoscale minus wide20 (same 320 features, one scale), has_vertical_edges: -0.0073 (standard error 0.0242), higher in 6 of 10 paired seeds.
- twoscale minus wide20, has_motion: +0.0687 (standard error 0.0408), higher in 8 of 10 paired seeds.
- twoscale minus wide80 (more parameters, one scale), has_vertical_edges: -0.0125 (standard error 0.0219), higher in 4 of 10 paired seeds.
- twoscale minus coarse16, has_vertical_edges: +0.0466 (standard error 0.0349), higher in 5 of 10 paired seeds.
- twoscale minus shipped, TEST_A balanced accuracy: -0.15 points (sd 1.39).

**Verdicts, with the bars that were fixed before the run:**

- Seeds 0-4: G1a (twoscale has_vertical_edges at least 0.65) PASS, 0.7375 against 0.65. G1b (no more than 1.00 point of TEST_A lost) PASS, 75.46 against the bar 74.23. G2 (the gain comes from the scale and not from the features) FAIL, -0.0242 against wide20 with 3 of 5 seeds positive.
- Seeds 5-9: G1a PASS, 0.7854. G1b PASS, 74.46 against the bar 74.00. G2 FAIL, +0.0096 with 3 of 5 seeds positive.
- G1a passes for the shipped model too, on the same seeds: 0.7280 and 0.7797. So passing it says nothing about the change.

**The hypothesis is refuted.** A second projection at a coarser scale does not lift either name: the paired differences against the shipped model are +0.0076 and +0.0044, inside their standard errors. It does not cost accuracy either (-0.15 points). The single shared 7x7 projection was never the reason the names looked weak.

The new projection was not ignored by the training, so the null result is not a dead arm: its weights moved 28-31% of their initial size (the shipped projection: 30-33%), its features have the same spread as the shipped ones, and the concept layer gives its 64 inputs as much weight per input as the 256 shipped ones (ratio 1.07-1.08; seeds 0 and 3; lens/runs/video/REAL-VIDEO-TWOSCALE-ALIVE.json).

## The one-ReLU claim, re-measured on ten paired seeds

The same shipped model with patch_relu on (the arm of FRONTEND-RELU.md), seeds 0-9, paired against the linear arm above. Seed 0 reproduces that document exactly (73.08 / 0.6901 / 0.6139).

| | linear front-end | one ReLU | ReLU minus linear, paired over ten seeds |
|---|---|---|---|
| has_motion, conditional | 0.7006 (sd 0.0720) | 0.6788 (sd 0.0926) | -0.0218 (standard error 0.0204), lower in 7 of 10 |
| has_vertical_edges, conditional | 0.7539 (sd 0.0887) | 0.7476 (sd 0.0749) | -0.0063 (standard error 0.0102), lower in 6 of 10 |
| TEST_A balanced accuracy | 75.11 (sd 2.32) | 73.92 (sd 3.22) | -1.19 points (standard error 0.50), lower in 8 of 10 |
| names, conditional audit | 6.3 of 8 | 6.2 of 8 | |

The ReLU does not buy the motion name: averaged over ten seeds it is lower than the linear front-end (see the table), and it is lower in 7 of 10 seeds. The accuracy cost is real, but it is 1.19 points, not 3.07. The headline of FRONTEND-RELU.md is withdrawn.

## Predictions against outcomes

Written before each run, in REAL-BENCH-TWOSCALE-PREDICTION.txt.

- P1, the harness reproduces seed 0 exactly: right (76.15 / 0.6187 / 0.6275).
- P2, the 0.65 bar will be missed, about 0.63: WRONG (0.7375 on seeds 0-4, 0.7854 on seeds 5-9). The premise that the name sits at 0.62 was a seed-0 artefact, and I had taken it from the board without re-measuring it.
- P3, twoscale minus wide20 stays inside plus or minus 0.03: right (-0.0242).
- P4, TEST_A within 2 points of the shipped model: right (75.46 against 75.23).
- P5, coarse16 is the weakest arm: half right. It has the lowest TEST_A (73.46) and a lower has_vertical_edges than the shipped model (0.7149 against 0.7539), but 73.46 is above the 72 I wrote.
- P6, the ReLU arm reproduces seed 0 exactly: right (73.08 / 0.6901 / 0.6139).
- P7, ReLU minus linear on has_motion stays inside plus or minus 0.05: right (-0.0218).
- P8, the ReLU costs accuracy in the mean and in at least 7 of 10 seeds: right (-1.19, lower in 8 of 10).

## Gradient checks

The new path (two projections joined with concat, then the concept layer) was checked against central differences in float64, 20 weights in every parameter tensor: maximum relative error 8.0e-09. The other arms: fine16 4.8e-09, twoscale 8.0e-09, wide20 6.5e-09, coarse16 3.8e-09, wide80 7.8e-09.

The ReLU control reports 0.038 on patch_proj.b. That is the check, not the gradient: a black patch gives a pre-activation of exactly zero, and a central difference across the kink of a ReLU is not the derivative. Tested directly: random inputs with no kink 1.3e-08; one black patch and a zero bias 7.8e-02; the same input with the bias moved to 0.001, 9.8e-10.

## What this changes

1. Never quote one seed of this benchmark again. The figures to quote are the ten-seed means above.
2. The names problem of the video model is not a failing front-end. It is that a name passes or fails by seed. Any repair must be judged on a seed mean, against the ten-seed baseline in this file, or it is noise.
3. Two repairs are now refuted on the same evidence: a second patch projection (this file) and one ReLU in the front-end (it costs 1.19 points and buys no name). Per-concept routing and the decorrelation penalty were refuted earlier on single seeds and should be re-read with that in mind.
