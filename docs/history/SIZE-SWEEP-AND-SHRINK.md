# Two questions, eight sizes: does transparency cost accuracy, and can the model be shrunk by deleting neurons?

**Date:** 2026-12-10 · **Scripts:** `lens/scripts/size_sweep.py`, `lens/scripts/shrink_neurons.py`,
`lens/scripts/shrink_neurons_retrain.py` · **Logs:** `lens/runs/image/SIZE-SWEEP.json`, `SHRINK-NEURONS.json`,
`SHRINK-RETRAIN.json`

---

## Part 1 — the size sweep: is "readable" as accurate as "regular" at every size, or only at one lucky size?

Eight capacities (`d` = 4, 8, 12, 16, 24, 32, 48, 64), Fashion-MNIST image task, same data, same 6 epochs, same lr, same
seed. Each readable model is compared against a plain MLP whose **parameter count is matched at that size**, so the
comparison is capacity-fair rather than an accident of one arm being bigger.

```
d     readable          plain (matched)      gap        names      mean AUROC   explain residual
 4    77.25% (1410 par)  29.15% (1600, h=2)   +48.10     4/16       0.839        0.0e+00
 8    77.00% (2634)      10.30% (2395, h=3)   +66.70     4/16       0.831        0.0e+00
12    78.55% (3858)      10.30% (3985, h=5)   +68.25     8/16       0.863        0.0e+00
16    79.25% (5082)      41.50% (4780, h=6)   +37.75     8/16       0.883        0.0e+00
24    79.25% (7530)      76.35% (7165, h=9)    +2.90     4/16       0.865        0.0e+00
32    79.20% (9978)      80.10% (10345, h=13)  -0.90     4/16       0.853        0.0e+00
48    80.70% (14874)     82.05% (15115, h=19)  -1.35     7/16       0.861        0.0e+00
64    80.80% (19770)     82.65% (19885, h=25)  -1.85     4/16       0.857        0.0e+00
```

**The headline "mean gap +27.45 points" that the script prints is a bad summary and should not be quoted.** It is dominated
by the three smallest sizes, where the matched plain net has 2–5 hidden units and cannot learn anything at all (10.3% =
chance). Beating a two-unit network is not evidence.

The honest reading of the eight rows:

1. **At small capacity the readable model is far better** — 77% against chance, at 1,410 parameters. The concept layer is a
   prior that makes tiny models trainable.
2. **Readable accuracy saturates around 80–81%** and barely moves from d=24 to d=64 (79.25 → 80.80). The concept bottleneck
   is the ceiling: more patch capacity cannot add information the 16 names do not carry.
3. **At adequate capacity the plain model edges ahead by 0.90–1.85 points** (d=32, 48, 64). Over the four sizes where the
   baseline is actually competent (d ≥ 24), the mean gap is **−0.30 points**.
4. **Transparency held at every size**: explain() residual was **exactly 0.0** in all eight runs, and 4–8 of the 16 concept
   names were established per size, best at d=12 and d=16 (8/16, mean AUROC 0.883).

**So the answer is: transparent is not a tax at adequate size — it is a wash (within 2 points) — and it is a large advantage
at small size, where the bottleneck acts as a useful prior. It is also a ceiling: past d=24, extra parameters buy the
readable model almost nothing, while the plain model keeps improving.**

---

## Part 2 — can the model be shrunk by DELETING neurons instead of compressing it?

Deleting a neuron keeps the object readable: what remains is the same architecture with fewer named concepts, and the
explanation is still exact arithmetic. Compressing produces a different object that has to be trusted again.

### Without retraining (a hard test)

Three criteria, greedy removal, 1-point budget: only **1 of 16** neurons could be removed (79.25% → 79.05%). The concept
layer is **not over-provisioned** — every neuron is carrying weight. Recorded as a negative result.

### With adaptation after each cut (how pruning actually works)

Delete the k least useful neurons, pin their answer rows to zero so training cannot resurrect them, fine-tune 3 epochs:

```
k     after delete   after finetune   vs baseline    params saved
1       79.40%          80.90%          +1.25 pts      266  ( 5.2%)
2       75.80%          80.80%          +1.15 pts      532  (10.5%)
3       75.65%          80.85%          +1.20 pts      798  (15.7%)
4       71.95%          79.95%          +0.30 pts     1064  (20.9%)
6       67.95%          79.30%          -0.35 pts     1596  (31.4%)   <- largest inside the 0.50-pt tolerance
8       55.05%          73.45%          -6.20 pts     2128  (41.9%)
10      39.60%          68.70%         -10.95 pts     2660  (52.3%)
12      30.85%          66.45%         -13.20 pts     3192  (62.8%)
```

**Answer: yes — 6 of 16 concept neurons (38% of the layer) can be deleted and the model recovers to within 0.35 points with
three epochs of fine-tuning, saving 1,596 of 5,082 parameters (31.4%).** Up to k=3 the model actually ends **better** than
before the cut (+1.20 points), which is the usual pruning-as-regularisation effect. Past k=6 the curve falls off a cliff:
at k=8 it loses 6.2 points, so the layer stops being redundant somewhere between 38% and 50% removal.

Note what is *not* claimed: this is one seed, one dataset, one criterion (lowest activation variance won the no-retrain test),
and the fine-tuning is 3 epochs at half learning rate. The cliff position is the honest uncertainty, and a second seed belongs
in the next run.

---

## What this means for the project, in one paragraph

Transparency is affordable: at matched capacity the readable model is within 2 points of a plain model across eight sizes,
and at small sizes it is far better because the concept layer is a useful prior. Its weakness is a ceiling near 81% on this
task, and its names are still the weak part (4–8 of 16 established). The shrink result is the encouraging one: a trained
readable model can lose 38% of its neurons and keep its accuracy, so "make it smaller after training" is a real operation on
this architecture, not a hope — and the object that remains is still explainable, which a compressed model is not.
