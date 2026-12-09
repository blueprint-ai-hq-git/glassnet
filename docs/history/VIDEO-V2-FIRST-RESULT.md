# VIDEO line, second attempt: a task that a filename cannot game

**Date:** 2026-12-09 · **Script:** `lens/scripts/train_video2.py` · **Log:** `lens/runs/video/video_v2_log.json`

## Why the old video number was thrown away

`video_v1` reported **val_acc 1.0000 at epoch 1** with two concepts. That number is real and worthless: its classes were
file provenance — `is_rendered`, `is_screen_record`, `is_dark` — so the label was a property of which folder a clip came
from. A model can score 100% on that by reading a path, not by seeing motion. It is recorded here as void, and the 1.0000
is not a result.

## The task that replaced it

A window is **3 consecutive frames** of a Fashion-MNIST item translating at a fixed velocity: frame *t* is the item shifted
by `(vx*t, vy*t)` with zero fill. The three frames are stacked as **3 channels** of one 28×28 input, so the existing
`PatchEmbed` → named concept layer → answer layer path is used unchanged (16 patches × 3·7·7 pixels).

The label is the **item class** (10 classes, chance 10%). Velocity is drawn **independently of class**, so a concept such as
`moves_right` carries no information about the answer. If the model is right for the wrong reason, the per-concept audit
shows it instead of hiding it.

Data: Fashion-MNIST, MIT licence (`DATA_LICENSES.md`). 12,000 train windows, 2,000 held-out windows. Manual-LR SGD on our
own ops; no optimizer library, no autograd library, nothing downloaded.

## Result

```
readable (10 named concepts)   ep8 77.00%   best 77.10% (ep7)   5,048 parameters
plain (no concepts)            ep8 56.35%   best 71.20% (ep5)  56,722 parameters
chance                                10.00%
```

`explain()` is exact arithmetic, not a story:

```
window 0 -> said 7 (true 7), logit 6.195 = bias 0.167 + sum of 10 concept terms
    has_motion   act 0.990 x weight +2.014 = +1.994
    is_dark      act 0.966 x weight +2.038 = +1.967
    moves_fast   act 0.800 x weight +2.059 = +1.647
    check: 6.195173 vs logit 6.195174 (residual 4.8e-07)
```

## What is honestly weak

1. **Only 3 of 10 names hold up.** Established (own AUROC ≥ 0.55 *and* margin over the best competitor > 0.10):
   `is_bright` 0.927 (+0.154), `is_dark` 0.900 (+0.402), `moves_right` 0.891 (+0.327). Everything else fails:
   `has_high_contrast` 0.686 (−0.102), `has_motion` 0.531 (−0.018), `moves_up` 0.854 (+0.059), `moves_fast` 0.558 (−0.140),
   `has_vertical_edges` 0.671 (−0.060), `left_right_symmetric` 0.674 (+0.015), `occupies_top` 0.972 (+0.049).
2. **The cause is visible in the supports, and it is my definitions, not the model.** `has_motion` is true on **93.0%** of
   windows and `has_vertical_edges` on **0.3%** — a property that is almost always on, or almost never, cannot be learned as
   a name. Those thresholds need replacing, not tuning.
3. **The plain baseline is not yet a fair comparison.** At lr 0.20 it sawtooths (43.0 → 71.2 → 56.4). So the headline
   "+20.6 points" is against an unstable arm and is **not** a measured readability cost. What *is* stable: the readable
   model reaches 77% from 5,048 parameters, i.e. **11× fewer parameters** than the plain arm's 56,722.
4. **The explanation is arithmetic-honest but not selective.** Answer weights sit near +2.0 for every class, so "top
   concepts" reduces to "largest activations". Sparsity pressure on the answer layer is needed before the reasons are
   *discriminating* rather than merely correct.

## What would make this line count

- Replace the near-constant concept formulas (`has_motion` at 0.93, `has_vertical_edges` at 0.003) with mid-frequency
  properties, then re-run the audit — target: ≥ 6 of 10 established.
- Re-run the plain arm at a stable lr (or with lr decay) so the readability-cost number is measured, not assumed.
- Add L1 pressure on the answer layer and re-check that `explain()` names 2–3 concepts rather than 10.

## Incident worth recording

The script was deleted from disk between the run and the write-up: an autopilot wake performed git housekeeping on the
2026-12-09 20:12 rebase and `train_video2.py` was **untracked**, so the cleanup removed it. The result log survived
(`lens/runs/` is gitignored). The file was restored from the run session and committed the same evening. Lesson: any script
that produced a number must be committed at the moment the number exists, never after the write-up.
