# Run 8 mid-run: decorrelation works (E1 passes), the readout still cannot use it (E2 fails)

Measured on run 8's own checkpoints. Run 8 = direct token-to-logits path + the state decorrelation penalty
(lambda 0.5), 4,735,714 params, batch 32, 1500 steps.

```
checkpoint      E1 state cosine      E2 KL across 6 words     distinct top-5
scan8_ep500     0.1717  (bar <0.5)   0.0150 nats (bar >0.05)   6/6
scan8_ep750     0.2261  (bar <0.5)   0.0151 nats (bar >0.05)   6/6
```

## Verdicts, by the rules written before the run
- **E1 PASS.** State cosine is 0.17-0.23, far under the 0.5 bar, against **0.9716** in run 6 with no
  decorrelation. The penalty does exactly what it was written to do, and it holds as training continues
  (0.17 at step 500 rising slowly to 0.23 at step 750, still 4x below the run-6 value).
- **E2 FAIL.** KL is 0.0150, essentially unchanged from run 5's 0.0102 and from the 0.0150 measured at 25
  steps. The readout's output distribution still barely depends on the input, even though the states now
  differ substantially.
- E3 (accuracy) and E4 (no repetition) are still open; the run is at step 900/1500.

## What the split means
This is the falsifier written into SCAN8-PREDICTIONS.md, word for word: "If E1 passes and E2 fails, the
decorrelation works but the readout still cannot use the difference, which points at the readout's capacity
to separate rather than the state."

So the state is no longer the problem. Two different inputs now produce genuinely different internal states
(cosine 0.17-0.23) and still produce nearly identical next-token distributions (KL 0.015). The bottleneck has
moved to the answer layer: a linear map from a 256-wide state to 12,002 logits, plus the direct path's
per-token term, is not separating six inputs whose states are already far apart. That is a capacity and
conditioning question at the readout, not a state question.

## Next, in order
1. Let run 8 finish for E3/E4 and the trained E2.
2. Readout levers, one at a time, prediction first: scale the state into the logits (the readout's own
   normalisation, in place of borrowing someone else's), then widen the readout before touching the state
   again. The state has earned a rest; the readout has not been touched yet.
3. Confirm the KL instrument itself: run the same six words through a deliberately perturbed readout to show
   the metric can move at all. If a known-different readout also gives 0.015, the metric is blind and every
   earlier "input-flat" conclusion needs re-reading.
