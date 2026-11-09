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
