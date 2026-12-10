# VIDEO line, fourth pass: deleting one redundant concept made the model simpler, more accurate AND more honest

**Date:** 2026-12-10 · **Script:** `lens/scripts/train_video3.py` with `VIDEO_DROP=is_bright` ·
**Log:** `lens/runs/video/video_v3_drop_is_bright_log.json`

## The prediction, written before the run

v3 established only **2 of 11** names and the audit table showed why: `has_high_contrast` scored **0.831 on `is_bright`'s
label** — the neuron named after contrast was a brightness detector. The pre-gate had already flagged those two concepts as
**|r| = 0.611** correlated, and v3 kept them both. The stated prediction was: *"drop the collinear twin and
`has_high_contrast` becomes established."* One knob, nothing else changed.

## Result

```
                          v3 (11 concepts)      v4 (10 concepts, is_bright dropped)
accuracy                  80.05%                80.75%          +0.70
parameters                5,315                 5,048           -267
worst pairwise |r|        0.611                 0.53            below the 0.60 block line
names established         2 / 11                6 / 10          nearly tripled
explain() residual        0.0-4.8e-07           0.0-4.8e-07     exact
```

The audit, in full (`EST` = own AUROC ≥ 0.55 **and** margin over the best competing name > 0.10):

```
EST   has_high_contrast     0.882   margin +0.120   over is_centred
EST   has_vertical_edges    0.781   margin +0.178   over occupies_top
EST   has_horizontal_edges  0.811   margin +0.201   over moves_fast
EST   left_right_symmetric  0.753   margin +0.132   over has_horizontal_edges
EST   occupies_top          0.847   margin +0.157   over moves_up
EST   is_centred            0.839   margin +0.142   over has_high_contrast
FAIL  has_motion            0.569   margin -0.077   over has_horizontal_edges
FAIL  moves_right           0.690   (best-other 0.764) margin -0.074
FAIL  moves_up              0.811   margin +0.085   (margin under the 0.10 bar)
FAIL  moves_fast            0.576   margin +0.028
```

**The prediction held.** `has_high_contrast` went from 0.750 with a **negative** margin to **0.882 with +0.120**: it stopped
being a brightness detector the moment its twin stopped competing for the same pixels. And the model got *better* while
getting *smaller* — removing a redundant concept is not a trade-off here, it is a strict improvement.

## What is left, and the pattern is now unambiguous

**Every static concept passes. Every motion concept fails.** Contrast, edges, symmetry, vertical position, centrality —
6 of 6 established. `has_motion`, `moves_right`, `moves_up`, `moves_fast` — 0 of 4.

That is not a naming accident, it is a missing input. The front-end gets three frames stacked as channels and projects
patches linearly; nothing in that path computes a frame **difference**, so the only motion evidence available is whatever the
linear projection happens to encode. Static properties need one frame; motion needs a temporal operand.

**Next test, one knob:** add a fourth channel = `|frame[2] - frame[0]|` (the explicit temporal difference) and re-audit.
Prediction, on record before the run: at least 2 of the 4 motion names become established, and accuracy rises above 81%.

## Honest limits of this result

- One seed, one dataset, one task. The *direction* is strong (4 new names from one deletion) but the exact counts are one
  run's.
- The large plain model still leads on accuracy: **82.55% vs 80.75%, a 2.0-point gap for 10.7× the parameters.** Transparent
  is competitive on this task, not ahead.
- `plain matched` at 10.40% (h=2, 4,736 params) is at chance and is **not** quoted as a win — a two-unit MLP cannot learn this
  task at all.
