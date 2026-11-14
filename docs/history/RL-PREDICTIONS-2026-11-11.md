# Predictions for the first RL ladder, written BEFORE the runs (2026-11-11 11:20)

Arm definitions (`lens/scripts/train_rl.py`, all starting from `matched_d512_s0_best.npz` = 25.52% on the fair split,
2,000 steps, batch 256, lr 0.05, one decision per row):

```
arm   objective
ce    ordinary supervised cross-entropy  (CONTROL: how much of any gain is just more training?)
rl1   reward = 1 if the sampled token is right, nothing else
rl2   rl1 plus a charge for re-using a token already visible in the window (lam_rep = 1.0)
```

## Predictions
- **P1** rl1 lands within 2 pp of ce on held-out accuracy. Theory says the two gradients point the same way
  (measured: cosine 1.0000 over 60,000 samples, `tools/gradcheck_pg_loss.py`), so rl1 should match the control and be
  noisier. If rl1 collapses instead, the estimator or the learning rate is wrong and every later arm is worthless.
- **P2** rl2 cuts the "sampled token already in the window" rate by at least half against ce.
- **P3** rl2 costs no more than 2 pp of accuracy against ce.
- **Falsifier for the whole approach:** if rl2 cannot move repetition while rl1 matches ce, reward shaping at this
  model size is not the lever. I will report that and not add a fourth arm dressed up as progress.

## What is deliberately not here yet
Multi-token sequences and credit assignment across steps. This ladder scores ONE decision per row: the smallest
problem that exercises sampling, reward, baseline, advantage, policy gradient and optimiser end to end. Sequences come
after this is proven, not before.
