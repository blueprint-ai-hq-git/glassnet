# 2026-11-26 - my held-out sets were never comparable across runs, and the same model has scored 4.74 to 6.92 nats on them

Found while trying to run the data-volume lever on the real model. Two separate faults, both mine, both caught before either
number was published.

## Fault 1 - the slice moved with the pool

The first launch drew held-out windows from the last 10% of whichever training pool the arm loaded. So the 200,000-window arm
and the 2,000,000-window arm were scored on different parts of the corpus. Stopped the unit before it finished.

## Fault 2 - the generator state moved with the pool size

The "fix" made the slice identical but not the windows: the SAME rng object drew the training windows first, so the held-out
draw began from a different RNG state whenever the number of training windows changed (6,000 against 200,000). Identical slice,
different windows. Arm A's baseline came out 6.8932 nats / 12.65%, arm B's 4.7383 / 30.93% - same model, same weights.

## The bigger finding: the same model scores anywhere from 4.74 to 6.92 nats

    held-out sample                   loss      accuracy
    test A (6,000 windows, 400k pool)  6.7324    12.83%
    test B (200,000 from 20M)          6.9352    12.20%
    200k windows, 16M pool             6.8932    12.65%
    canonical set (4,000 windows)      6.9218    13.33%
    2M windows, 80M pool               4.7383    30.93%

Same `direct1024_d512` weights in every row. A 2.2-nat spread in what "this model scores" means. The prepared corpus is a mix of
several sources with very different entropy, so a random 4,000-window held-out sample can land mostly on easy text or mostly on
hard text. **No cross-run number from before today is comparable to any other**, and any published figure that was not measured
in the same run as its comparison is unreliable.

## What still stands

Every comparison reported today was WITHIN one run, both arms scored on the same windows in that run:

    replay on small copy      +0.93 accuracy points (3 seeds)
    concept loss              neutral (3 seeds)
    coverage alone            +0.110 nats (3 seeds)
    replay+coverage           +1.292 nats (3 seeds)
    replay on the real model  +0.04 then -0.03 (3 seeds each)

Those are valid, because the arms shared a held-out set. The invalid part was ever comparing a number from one run to a number
from another, which I did when I wrote that the model "scores 12.15%".

## Permanent fix

The held-out set is now drawn ONCE from its own generator (seed 20261126), saved to `lens/runs/OLD-HELDOUT-CANONICAL.npz`, and
loaded by every subsequent run. It cannot drift with the pool size, the training draw, or the seed. Any future number that needs
comparing to another must name this file.
