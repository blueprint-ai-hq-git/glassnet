# Two refuted fixes, then a measurement error in our own name audit

**Date:** 2026-12-11 · **Arms:** routing, decorrelation, conditional audit · **Logs:** `lens/runs/video/REAL-BENCH-*.txt`

## The defect these arms attacked

In every modality a concept neuron fires on another concept's signal. On the video task `is_bright` scored **0.991** on its
own concept while `has_high_contrast` scored **0.949** on that same neuron — near-copies. The cause was structural: all K
concept neurons read all P·D patch features through one shared matrix.

## Arm 1 — per-concept input routing: refuted

Each concept neuron read only its own 1/K slice of the input (mask re-applied after every optimizer step, parameter count
unchanged at 4,442).

```
                       balanced acc      names (margin audit)
baseline                 76.15%              3 / 8
routed                   67.69%  -8.46       1 / 8
```

With 32 of 256 features a neuron cannot compute its own concept well enough to be faithful to it. Starving the input costs
both accuracy and faithfulness.

## Arm 2 — decorrelation penalty: refuted at lam 0.1

Instead of starving inputs, push look-alike activations apart in the loss: add `lam * sum_{i<j} corr(h_i, h_j)^2`. The
gradient was hand-derived and **checked numerically before use: maximum error 1.83e-08 of the gradient scale, tolerance
1e-06** (`probe/gradcheck_decor.py`).

```
                       balanced acc      names (margin audit)
baseline                 76.15%              3 / 8
decor lam 0.1            76.15%  +0.00       1 / 8
```

Accuracy is untouched and faithfulness gets **worse**. That is the interesting part: if two concepts genuinely co-vary in the
data, forcing their neurons apart pushes a neuron away from the very concept it is supposed to represent.

## The real finding: the audit itself was charging neurons for the data's correlation

If `is_bright` and `has_high_contrast` genuinely overlap in the data (measured earlier at |r| = 0.611), then a neuron that is
**faithful** to `is_bright` necessarily also scores high on `has_high_contrast`. The margin audit
(`own AUROC - best other AUROC > 0.10`) therefore marks a correct neuron as a failure — the metric confuses "this neuron is
sloppy" with "these two concepts are really correlated".

**Conditional audit** asks the fairer question in a stratum: *among rows where the neighbour's concept is FALSE, does this
neuron still separate its own concept, and does it lose much by holding the neighbour out?* A neuron that is a copy of its
neighbour collapses toward 0.5 in that stratum; a faithful one keeps working.

```
concept                 own AUROC   conditional   drop     margin audit   conditional audit
is_bright                 0.991      untestable     -          no               no
has_high_contrast         0.974       0.848       0.126       no              EST
has_motion                0.852       0.628       0.224       no               no
has_vertical_edges        0.843       0.619       0.225       no               no
has_horizontal_edges      0.960       0.896       0.063       no              EST
left_right_symmetric      0.909       0.830       0.079      EST              EST
occupies_top              0.936       0.905       0.031      EST              EST
is_centred                0.943       0.930       0.014      EST              EST

                             names established   3 / 8        5 / 8
```

`is_bright` is untestable under this metric: its most-correlated neighbour is *true* everywhere in the stratum that would
test it, so there is no comparison group. Recorded as untestable, not as a pass.

## How this must be reported (rule compliance)

The margin audit's past verdicts **stand**. This is a *new, additional* measurement introduced because the old one is
confounded by data correlation — it is not a redefinition of the old gate to make results look better, and the two numbers are
always reported together. Which one becomes the standard for future claims is the owner's decision, not mine.

## What this changes about the architecture argument

Arm 2 failing while the conditional audit passes suggests the collinearity was never the disease I thought: the neurons do
retain their own concept's signal when the correlated neighbour is held out (0.62–0.93). The genuinely weak names are
`has_motion` and `has_vertical_edges` (conditional 0.62, drop 0.22), i.e. the **motion** concepts, which is consistent with
the video front-end being a single shared 7x7 patch projection at 28x28.

So the next single-variable candidate is not a loss term and not input routing, it is the **front-end**: more than one patch
projection, so motion and edges can be represented separately. That is a capacity change in the front-end only, with the
concept layer and answer layer untouched.
