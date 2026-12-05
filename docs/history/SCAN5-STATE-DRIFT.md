# Run 5: the fix holds, but state similarity is climbing steadily (2026-11-09)

Three measurements on the same six prefix-free words, same checkpoint family, same metric:

| checkpoint | steps | radius | state norm | tanh slope | pairwise cosine (max / mean) |
|---|---|---|---|---|---|
| standalone test | 120 | 0.900 | ~1.6 | 0.9896 | **0.2068 / 0.1216** |
| scan5_ep250 | 250 | 0.900 | ~2.0 | 0.9840 | **0.5029 / 0.4385** |
| scan5_ep500 | 500 | 0.900 | ~2.5 | 0.9751 | **0.6878 / 0.6449** |

## What this says
The saturating-collapse of run 4 is not happening: radius stays exactly 0.900, and the tanh stays
responsive (slope 0.975 against 0.005 in run 4). But the states of six different words are converging
monotonically: 0.21 -> 0.50 -> 0.69. That is a trend, not noise, and it is heading for the 0.9 bar I set
as the input-blindness threshold.

If it continues at this shape, cosine crosses 0.9 somewhere near step 1000, which would mean the core
drifts back into ignoring its input while loss and accuracy keep looking normal - the exact failure mode
that hid run 4's fault.

## What I am NOT doing
Not changing the running arm. One knob per arm: this is the radius-0.9 arm, and it finishes as such.

## The next experiment, decided in advance
Two candidates, both cheap, tested on the same six words at the same step count:
1. **Target radius 0.7** instead of 0.9. If similarity is driven by the recurrent loop's gain, this
   lowers the drift rate.
2. **Explicit decorrelation**: penalise the cosine between states of different inputs directly, which
   attacks the symptom rather than the gain.
Prediction before either runs: candidate 1 reduces the slope but does not remove it; candidate 2 removes
it but may cost accuracy. If candidate 1 removes the trend outright, my prediction is wrong and I will
say so.

## Measured state identity stays a public number
This is now tracked per checkpoint: docs/history/SCAN5-MIDRUN-STATE-CHECK.md and this file.

## Update, checkpoints 750 and 1000: the drift decelerates, my extrapolation was wrong

| checkpoint | steps | cosine max | mean | tanh slope |
|---|---|---|---|---|
| standalone | 120 | 0.2068 | 0.1216 | 0.9896 |
| ep250 | 250 | 0.5029 | 0.4385 | 0.9840 |
| ep500 | 500 | 0.6878 | 0.6449 | 0.9751 |
| ep750 | 750 | 0.7680 | 0.7358 | 0.9671 |
| ep1000 | 1000 | **0.8088** | 0.7823 | 0.9607 |

Increments: +0.30, +0.19, +0.08, +0.04. The similarity is approaching a plateau just under the 0.9 bar,
not crossing it.

**I predicted a crossing near step 1000 and that was wrong.** The trend is decelerating, so the radius-0.9
constraint is sufficient for this run rather than merely slowing a collapse. Both readings are recorded
because I wrote the prediction down before the checkpoints existed.

State norms rose 1.6 -> 3.1 across the same span while staying far from the 15.96 saturation of run 4,
and the tanh slope stays above 0.96 throughout.
