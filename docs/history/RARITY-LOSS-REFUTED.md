

---

# RARITY-WEIGHTED LOSS: REFUTED BY ITS OWN FALSIFIER (2026-11-19 11:00)

The first attempt at "our own training method" that follows from a measured failure. The measured failure: 11,002 of 12,002
vocabulary entries sit beyond rank 1,000 and occupy 14.41% of all training positions, while the rare-token bands scored **0.00%**.
So the loss reweighted every scored position by inverse frequency,
`w = (median_count / (count + 1)) ** alpha`, clipped to [0.05, 50], normalised to a weighted mean.

The predictions were written down before the run, including the falsifier:

- **P1** weighted arms gain >= 3 points on the tail band and on ranks 501-2000 - **FAILED**
- **P2** they lose <= 3 points on top-20 - **MET** (-2.22)
- **P3** overall falls <= 2 points - **MET** (-1.63)
- **FALSIFIER** "if the tail band does not improve (<= +1 point), the weighting does not actually change rare-token behaviour and
  the method is dead" - **FIRED**

```
band                 alpha=0 (plain)   alpha=1 (rarity)   change
top-20                    32.74%            30.52%        -2.22
ranks 21-500               9.67%             8.26%        -1.41
ranks 501-2000             0.00%             0.00%         0.00   <- the band it was aimed at
TAIL (rank > 2000)         0.00%             0.00%         0.00   <- the band it was aimed at
overall                   20.07%            18.44%        -1.63

held-out (trainer line)   22.91%            21.08%        -1.83   (loss 9.3447 vs 9.6752)
```

**Rarity weighting made every band worse, including both bands it was designed to help, which stayed at exactly zero.**

## What this means

The weighting works on the loss exactly as specified - the gradient check passed at alpha = 0, 1 and 2 (worst 5.9e-10) and was
proven inert at alpha = 0. It simply does not change what the model can represent: at this budget the model has **no** rare-token
ability to reallocate toward, so redistributing loss weight only distorts the frequent band it already handles. The binding
constraint is representational capacity and/or training budget, not how the loss is weighted.

**So the training-method idea is dead, and the falsifier says so before I could rationalise it.** The next method must attack
capacity or the data, not the loss weighting - and the parameter audit already points at where the capacity went (62.3% into an
answer table, 1.3% into computation).

Honest scope: 2,500 steps, 4.7M parameters, one seed. A single seed cannot rule out a small effect, but it can and does rule out
the >= 3-point gain that was predicted, and the bands it targeted did not move at all.


## The third arm completes it: a monotone dose-response in the WRONG direction (2026-11-19 11:30)

```
alpha=0 (plain loss)        22.91% held-out   loss 9.3447
alpha=1 (rare weight)       21.08%            loss 9.6752
alpha=2 (more rare weight)  17.61%            loss 9.7392
```

More rarity weighting is monotonically worse. That is a dose-response, which is stronger evidence than a single point: the effect is
not noise around zero, it is a consistent cost that grows with the dose. The bands it was aimed at stayed at **0.00%** in the alpha=1
arm, so the weight is being paid on the frequent band and never collected anywhere else.

Also worth noting: `alpha=2` also has the *lowest* held-out-minus-train gap (+0.77 against +2.87 for plain). The gap shrank because
the model fitted LESS, not because it generalised better - a smaller train/held-out gap is not automatically a better model, and this
is a clean example of the metric moving the "good" way for a bad reason.


## Authoritative band table at 1040 windows (the 104-window figures above are superseded)

The arm script graded all three checkpoints at **1040 windows**, which is the protocol established after the low-N unreliability was
measured. These are the numbers to quote:

```
checkpoint       top-20   ranks 21-500   ranks 501-2000   TAIL(>2000)   overall   constant
rare0 (plain)    33.54%      7.55%           0.00%          0.00%        19.80%    14.29%
rare1 (alpha=1)  31.00%      6.37%           0.00%          0.00%        18.08%    14.29%
rare2 (alpha=2)  26.99%      3.43%           0.00%          0.00%        14.99%    14.29%
```

Two things this settles that the 104-window table could not:
- the monotone degradation holds at 10x the sample (33.54 -> 31.00 -> 26.99 top-20; 19.80 -> 18.08 -> 14.99 overall);
- both bands the method was aimed at are **0.00% at ~8,700 positions each**, i.e. genuinely zero and not "zero at a small sample".
  The earlier 104-window numbers (32.74 / 9.67 / 20.07 for rare0) were within sampling error but are superseded by these.
