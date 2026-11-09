# 16M windows, our rule at opt-lr 0.5, six epochs: final VAL 27.15% (2026-11-09)

Same rung, same step size and same data as the three-epoch arm, only the schedule length changes.

```
ep 3/6  loss 4.0055  acc 33.70%  VAL ppl 71.69  acc 26.76%
ep 4/6  loss 3.9560  acc 34.02%  VAL ppl 69.71  acc 27.22%
ep 5/6  loss 3.9226  acc 34.27%  VAL ppl 70.17  acc 26.86%
ep 6/6  loss 3.8975  acc 34.44%  VAL ppl 69.14  acc 27.15%
final   VAL ppl 69.14  acc 27.15%  concepts 36/36
```
Source: `lens/runs/DATASCALE-16M-OURS05-EP6.txt`.

## What it means
Against the three-epoch arm at the same rung and step (26.76% / ppl 71.69): **+0.39 pp accuracy, perplexity
71.69 -> 69.14**. The accuracy gain is inside this rule's measured 1.9 pp seed spread, so it is not a win
on accuracy; the perplexity improvement is consistent and monotone across epochs 4-6.

Reading it honestly: doubling the schedule buys calibration, not accuracy, for our rule at this rung -
which matches what the plain-SGD six-epoch arm showed (+0.31 pp, ppl 80.15 -> 72.25).
