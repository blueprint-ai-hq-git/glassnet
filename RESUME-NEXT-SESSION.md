# RESUME HERE — state saved 2026-11-14 14:52 (after a force shutdown)

## Why this file exists
The machine was force-shut-down at ~14:49 while a save was in progress. **The first commit was lost** because this external
NTFS disk still had git's writes in cache. Everything was re-committed as **4c5c1ac** and the disk was flushed with `sync`
afterwards. Verify with `git log --oneline -1` before doing anything else; if HEAD is not 4c5c1ac or later, re-run the commit.

**Lesson for every future session: after `git commit` on this disk, ALWAYS run `sync`. A commit is not durable until the
kernel flushes it, and a forced shutdown discards unflushed writes.**

## Where the work stands: the IMAGE readable line is CLOSED
Every lever was measured, not assumed. Best honest configuration:

```
12 per-region concepts -> 32 single-concept rules -> 10 classes
accuracy     81.95% +/- 0.53   (3 seeds, Fashion-MNIST)
parameters   10,166
honesty      1 of 12 concepts mislabeled; 0 of 12 below 0.50 own-label correlation
explain()    verified causal: removing the top-2 named rules removes 346.7% of the logit
             margin vs 10.8% for two random rules
cost         2.42 points vs a plain MLP of the same size (84.37% +/- 1.04)
```

What was closed, with the number that closed it:
- concept labels were redundant (8 pairs above 0.80) -> de-duplicated selection gave **0 of 14 mislabeled** where the shipped set
  had 2 of 14
- more concepts is not the fix (22-set: gap widens to 3.13, 3 mislabeled) -> rejected
- per-region concepts: recovered only 0.37 of the 2.79-point gap -> resolution is real but small; ~2.4 points is close to
  irreducible for a small readable middle layer
- rule count saturated (R=64 no better than R=32)
- `--keep` is a DEAD KNOB at lam 0.02 (every rule carries one weight) - do not tune it again
- sparsity (lam) is load-bearing: removing L1 collapses post-prune accuracy 77.36% -> 52.02%
- coverage penalty cannot beat L1 at lam 0.02
- trimming unused concepts costs 1.55; masking them from the rule layer is free (-0.13)
- 5-6 concepts are training-time only and are now physically barred from the rule layer

## The next piece of work, already scoped
The CHAT model (the live goal) has a **36-concept** middle layer (`lens/concepts.py`, `Concept(name, ids)` where ids are token
ids — hand-listed WORD CLASSES, not pixel statistics). Run the same defect check that fixed the image side, adapted:
**measure token-list overlap between the 36 concepts.** If two word-class concepts share most of their vocabulary, no pair of
concept neurons can both mean their own name. That is set arithmetic on the definitions — no GPU, seconds of CPU — and it is the
cheapest high-value measurement available.

Then, if the overlap is real: apply the same discipline to the chat line (de-duplicated concepts, single-concept rules,
min-contribution floor, rule-layer masking, causal explain()).

## Cautions carried forward
- Never touch `origin-DISARMED-2118` (it contains a token in its URL); the live public repo is `/home/yahya/glassnet-public-prep`.
- Public repo is clean and pushed at **732aff1**.
- Games (Sober/Roblox) were running at resume time: no heavy CPU/GPU work while a game is up.
- Never commit `data/`, `*.npz`, weights or keys (all gitignored; verified 0 ever committed).
