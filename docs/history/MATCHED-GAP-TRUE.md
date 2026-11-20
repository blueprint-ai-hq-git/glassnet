# Matched readable-vs-plain comparison: the 3-seed number, and two runner bugs that hid it (2026-11-18)

The comparison Yahya asked about by name does exist, and it now has the uncertainty this project requires. It also had two defects that made its own summary
report the opposite of what happened, and those are fixed.

## The measurement

Same recipe, three seeds, a parameter-matched plain control trained **inside the same run** (this is the rule: a readability claim needs its own control, not a
neighbouring run):

```
seed   readable      plain      gap   honesty
0        84.36%     86.42%   -2.06    100.0%
1        84.27%     85.81%   -1.54     92.3%
2        83.69%     84.67%   -0.98    100.0%

matched gap over 3 seeds: mean -1.53 points  sd 0.44  (values -2.06, -1.54, -0.98)
readable mean 84.11% | plain mean 85.63% | concept honesty mean 97.4%

P1 mean gap between -1.0 and -2.6  -> HOLDS
P2 mean above -3.0 (not the published 4.96) -> HOLDS
P3 honesty >= 85% mean -> HOLDS (97.4%)
FALSIFIER NOT TRIGGERED
```

Every gate written before the run holds. **The honest headline is that the readable model is 1.53 points WORSE than a plain model of the same size, not better** -
the published 4.96-point gap compared a 24,458-parameter readable model against a 101,770-parameter baseline, and at matched size the sign flips.

## The two bugs that hid this

1. **Doubled output path.** `train_image.py` prefixes the run directory itself, so `--out lens/runs/image/match3_s0` lands at
   `lens/runs/image/lens/runs/image/match3_s0_log.json`.
2. **A summary that reported the opposite of the truth.** The summary glob was `lens/runs/image/**/match3_s*.json`, which matched nothing once the path doubled, and the
   runner's else-branch printed **"NO RESULTS - every arm failed. See the per-arm *.full.log files."** All three arms had passed, all three full logs end normally, and
   three JSONs existed the whole time.

That is the **false-completion defect in reverse**: a runner announcing failure it did not observe. Fixed in the runner (glob now matches `match3_s*_log.json`, and
the else-branch says "the summary could not find its inputs", never "the arms failed"), and the statistics above come from `tools/matched_gap_summary.py` reading the
real files, including the recovered copies.

## What this means for "every layer must beat the plain model"

It is **not true today** and this is the measurement that says so: readability costs 1.53 points at matched size. The next work is not another end-to-end gap - it is a
**per-layer breakdown** of where those 1.53 points are lost: the concept layer's own cost (zero it, shuffle it, drop one concept at a time), the answer layer's cost,
and the rule layer's sparsity. The model gets fixed layer by layer only after each layer's cost is measured separately.
