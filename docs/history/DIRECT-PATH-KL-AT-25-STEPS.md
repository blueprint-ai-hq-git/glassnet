# Direct path, KL measured at 25 steps: D1 FAILS, but ranking changed 6 of 6 (2026-11-09)

The KL measurement that timed out last wake was run at a small budget that fits: 25 steps, batch 4.

```
25 steps in 82s: loss 9.3913 acc 0.00%
KL across six prefix-free words: max 0.0150 nats   (run 5, no direct path: 0.0102)
state cosine: max 0.0743 (bar 0.9)
distinct top-5 sets across the six words: 6 of 6
D1: FAIL - still input-flat
```

## The verdict, by the rule written before the test
**D1 FAILS.** The bar was KL above 0.05 nats and the measurement is 0.0150. I am not moving the bar after
seeing the number. This is also a 25-step model, which is why the bar was always going to be judged on
run 7 rather than here.

## What the same measurement shows on the other axis
Two numbers disagree in spirit and both are true:
- **KL 0.0150 nats** says the probability MASS is still dominated by frequent tokens, i.e. the
  distribution shape has barely moved.
- **6 of 6 distinct top-5 sets** says the RANKING of the next tokens is now different for every one of the
  six words, which it was not before the direct path (every prompt previously produced the same top-5).
- **state cosine 0.0743** says the internal states are now sharply distinct (run 4 was +1.0000).

So the direct path changes WHAT the model prefers at the top of the list while the bulk of the probability
stays on the prior. A rank-level measure would pass where a KL measure fails. That is a genuine property
of the model now, not a scoring trick to be argued about - and it means the honest headline is "ranking
changed, distribution shape has not".

## Consequence for run 7
D1 stays as written (KL above 0.05). Run 7's report will carry the same three numbers, plus accuracy, so
the two axes can be read together rather than picking whichever one looks better.
