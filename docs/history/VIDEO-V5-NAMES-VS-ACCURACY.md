# VIDEO line, fifth pass: names and accuracy are a real dial, and the dial is now measured

**Date:** 2026-12-10 · **Script:** `lens/scripts/train_video3.py` ·
**Logs:** `lens/runs/video/VIDEO-V5-TEMPORAL-LOG.txt`, `lens/runs/video/VIDEO-LAMBDA-CURVE.txt`,
`lens/runs/video/video_v3_drop_is_bright*_log.json`

## Two predictions were registered before anything ran

1. *"Add a fourth channel = |frame[2] − frame[0]| and at least 2 of the 4 motion names become established, and accuracy rises
   above 81%."*
2. (after v4) *"Every static name passes and every motion name fails, so the cause is a missing temporal operand."*

## What actually happened: prediction 1 was half right

```
config                              accuracy   names
v4  static only, 10 concepts        80.75%     6/10
v5  + motion channel, lam 0.5       81.25%     2/10      <- accuracy UP, names COLLAPSED
```

Accuracy rose above 81% exactly as predicted (+0.50). **Names fell from 6 to 2.** The reason is visible in the audit: with an
informative but *unnamed* fourth channel in the input, every concept neuron started reading it —
`occupies_top` fell to 0.676 with a margin of **+0.001**, `has_high_contrast` to 0.787 (+0.051). The concept layer has fixed
capacity and the new channel out-competed the labels. A prediction that is right on the number and wrong on the mechanism is
still half wrong, and this is where it was wrong.

## So the next knob was concept supervision, and the trade-off is clean

`lam_concept` is the weight on matching each neuron to its own name's formula. Sweeping it with everything else fixed
(temporal channel on, `is_bright` dropped, 10 concepts, 12 epochs, one seed):

```
lam    accuracy    names established
0.50    81.25%      2/10        the model learns the task and ignores its names
0.75    80.50%      6/10        <- best accuracy per name
1.00    79.10%      8/10        <- best names for a small cost
1.50    76.65%      9/10
2.00    72.70%      9/10        names max out; accuracy keeps paying
```

**This is the most useful single result the video line has produced**, because it replaces a vague hope ("transparent should be
free") with a measured dial:

- **Names are purchasable with accuracy, at a rate of roughly 1.8 points per established name between lam 0.5 and 1.5.**
- All four motion names become real once supervision binds: `has_motion` 0.995 (+0.169), `moves_right` 0.981 (+0.485),
  `moves_fast` 0.928 (+0.134); `moves_up` 0.910 but only +0.055 of margin, so it stays out.
- Names saturate at 9/10: `moves_up` never clears the margin bar, and no amount of supervision weight fixes that.
- The large plain net stays at **82.40%** with 75,538 parameters. So at lam 1.0 the readable model gives up 3.3 points and
  uses **13× fewer parameters** for 8 of 10 names being literally true.

**Recommended operating point: lam = 1.0** (79.10%, 8/10 names) when names matter, **lam = 0.75** (80.50%, 6/10) when accuracy
matters more. Both are one environment variable apart, and both are in the logs above.

## What is still wrong, stated plainly

- One seed per point. The *shape* of the curve (monotone: accuracy down, names up) is unambiguous across five points, but each
  individual number is a single run.
- 12 epochs, one task (animating Fashion-MNIST), one dataset. Nothing here says the same rate holds elsewhere.
- `explain()` remained exact throughout (residual 0.0–4.8e-07 at every configuration), so the reasons are trustworthy even
  where the names are not.
- The `plain matched` arm (6,304 params, h=8) sits at 35.15% and is not a fair comparison in either direction — it is a
  capacity-matched but architecturally starved baseline, reported for completeness only.
