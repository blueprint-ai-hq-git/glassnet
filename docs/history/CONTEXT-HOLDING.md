# Does the model use its context? Measured, 2026-11-09

Tool: `lens/scripts/pos_accuracy.py`. The target token is predicted after exactly k real tokens, the
rest of the 32-wide window left-padded with id 0 (the trainer's own convention). 200 samples per
length, drawn from the held-out tail of the corpus (tokens 293,725,090..294,225,026), which no arm was
trained on.

Checkpoint: `datascale_2m_ours05_s0_best.npz` (d=256, window 32, 36 concepts).

| context | accuracy | perplexity |
|---|---|---|
| 1 token | 10.50% | 1304.58 |
| 2 | 12.50% | 687.99 |
| 4 | 13.50% | 610.68 |
| 8 | 20.00% | 982.53 |
| 16 | 26.00% | 334.94 |
| 24 | 27.00% | 292.01 |
| 32 | 30.00% | 146.97 |

Prediction, written before the run: accuracy rises with k, fastest between 1 and 8. What happened:
it rises at every step and the biggest single jump is 8 -> 16 (+6.00 pp), not 1 -> 8. So the shape is
roughly right and the detailed guess was wrong.

Verdict: the fixed 32-token window IS being used - accuracy nearly triples from 1 token to 32, and
perplexity falls 8.9x. The window is not decorative.

Limits stated: 200 samples means each point is +-0.5 pp granularity; one checkpoint; one corpus; the
padding convention differs from natural short contexts, so the k=1 point is a lower bound rather than
a measurement of what a one-token prompt really feels like.
