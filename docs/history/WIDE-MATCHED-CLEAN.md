# Matched-capacity 26-slot arm, clean recipe: 30 epochs, INCONCLUSIVE by the pre-registered gate

Run: `widematched26_s0_clean`, started 2026-12-10T17:44:24+05:30, finished 2026-12-10T20:16:39+05:30 (exit 0,
30/30 epoch lines). Source log: `lens/runs/WIDE-MATCHED-CLEAN-LOG.txt` (local). 2,560,778 parameters, d=302,
26 kept concept slots of 43 defined, window 64, vocab 6,256, 356,940 train / 7,130 val windows,
eval n=5,979 assistant positions.

## Why this arm exists

The earlier density arm (`widematched26_s0`) was SIGTERM'd at ep6/30 (exit 143) and had also been given
`--density-topk-concepts 26`, so it was never the capacity control it was labelled as. Its "READING B - 13.13%"
line is an artefact of a partial, contaminated arm and is not quotable. This arm is the density arm minus
`--density-topk-concepts`, run to the full 30 epochs.

## Pre-registered readings (fixed before the first launch, never changed)

- A (capacity explains the effect): by-position accuracy >= 61.0%
- B (the extra named slots carry the gain): <= 57.5%
- otherwise: INCONCLUSIVE

## Measured

By-position (assistant-only) accuracy per epoch, eval n=5,979:

| epoch | acc | by-position ppl | VAL ppl |
|---|---|---|---|
| 1 | 21.07% | 188.36 | - |
| 5 | 37.01% | 73.35 | - |
| 10 | 45.07% | 72.32 | - |
| 15 | 51.00% | 82.94 | - |
| 20 | 54.86% | 100.71 | - |
| 25 | 56.36% | 121.87 | - |
| 26 | 56.90% | 126.47 | 506.77 |
| 27 | 56.90% | 132.03 | 524.82 |
| 28 | 56.90% | 138.81 | 567.31 |
| 29 | 58.09% | 147.81 | 608.73 |
| 30 | 57.60% | 158.98 | 667.50 |

The ep30 line in the trainer log reads `ASST(by-position) acc 57.60%`, and the final summary line of the same
log reads `final by-position accuracy 57.60%`; ep29's 58.09% is a single-epoch high that the last epoch gives back.

Verdict line, verbatim from the log: `57.60% sits between 57.5 and 61.0: no verdict`.

## What the numbers actually say

1. The pre-registered test does not separate the hypotheses at this trajectory: 57.60% is 0.10 points above the
   B boundary. That is inside run-to-run noise and must not be read as "capacity is not the explanation".
2. The last four epochs are overtraining, not learning: by-position perplexity rises 126.47 -> 158.98 (+25.7%)
   and VAL perplexity 506.77 -> 667.50 (+31.7%) while accuracy moves 56.90 -> 58.09 -> 57.60. So the arm's
   endpoint is a divergence point, and any longer run of this recipe would need a stopping rule, not more epochs.
3. Concept fidelity at the end: 25 of 26 named concepts pass their AUROC audit (coverage 100.00%); the single
   FAIL is `contains_profanity`, whose support is 0.0054 and which never produced a scored audit, i.e. a
   data-sparsity failure and not a wrong name.

## Checkpoint selection does not rescue the verdict (audit, 2026-12-10 20:35)

The obvious objection to "INCONCLUSIVE" is that the *last* checkpoint diverged and an earlier one would have
crossed the bar. That is checkable from the same log without retraining, because every epoch prints its own
by-position accuracy. Parsed all 30 epoch lines (`lens/runs/WIDE-MATCHED-CLEAN-LOG.txt`):

```
best by-position accuracy over the whole run : 58.09%  (epoch 29, n=5979)
final checkpoint, epoch 30                   : 57.60%
best - final                                 : +0.49 points (the last epoch gives 0.49 back)
epochs at or above bar A (61.0)              : NONE (0 of 30)
best-case shortfall to bar A                 : 2.91 points
lowest VAL ppl                               : 138.63 (epoch 5); ep30 667.50 (+381.5%)
lowest by-position ppl                       : 67.30  (epoch 8); ep30 158.98 (+136.2%)
```

Read against the same pre-registered bars, the best epoch and the final epoch land in the same place:

```
best-acc checkpoint ep29  58.09%   vs A>=61.0 not met, vs B<=57.5 not met -> INCONCLUSIVE
final checkpoint   ep30   57.60%   vs A>=61.0 not met, vs B<=57.5 not met -> INCONCLUSIVE
```

So the null result is a property of the recipe over its whole 30-epoch course, not an artefact of the
endpoint: at no point in 18 minutes of training did this arm come within 2.91 points of bar A. The bars are
unchanged, and the honest sentence stays "INCONCLUSIVE at 0.10 above the lower bar".

One sharpening for the next run: the two instruments disagree about where the run peaked. Validation
perplexity bottomed at epoch 5 and by-position perplexity at epoch 8, while accuracy kept climbing to epoch 29.
That is the signature of a model whose rank ordering keeps improving while its probability mass gets worse --
exactly what a stopping rule has to be written against (best held-out accuracy, not perplexity), and it means
the next arm of this recipe should be scored per epoch on accuracy and stopped on the first non-improving one.
