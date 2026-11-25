"""SELF-SENSE EXPERIMENT: can the model choose its own training data and learn faster?

THE IDEA (in plain words). Right now training picks examples at random. That wastes steps: a random example is often
something the model already knows perfectly (zero learning) or something so noisy it can never learn it (pure harm).
A "super sense" means the model looks at its own surprise and chooses: learn the things that are new AND learnable,
skip the things that are already known, skip the things that are noise, and never repeat the same example.

WHAT THE PROJECT ALREADY MEASURED (from lens/runs, not my opinion): width, more passes, attention changes and
tokens-per-example ALL failed to raise held-out accuracy at 20k windows. Only MORE DISTINCT DATA worked:
4.7 -> 11.7 -> 18.2 -> 27.0% as windows went 2k -> 2M. So the lever is data selection and data distinctness,
which is exactly what this experiment tests.

THREE ARMS, ONE NEW THING EACH (so we know which piece did it):
  A random      uniform sampling. The control.
  B novelty     uniform among the LEAST-USED windows. Tests deduplication alone.
  C self-sense  novelty + surprise band: prefer windows whose recent loss is neither ~0 (known) nor extreme (noise).

GATE (written before running): at 600 steps, arm C's held-out loss must beat arm A by a clear margin, and arm B tells us
whether the gain came from deduplication or from the surprise band. Falsifier: if C does not beat A, the idea fails at
this scale and I report the failure with the numbers rather than dressing it up.

HONESTY: same seed, same init, same step count, same held-out windows for every arm. Held-out windows are never trained on.
"""
import json
import os
import sys
import time

import numpy as np

ROOT = "/run/media/yahya/HARD DISK 4/GlassNet"
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from lens.glass_lm import GlassLM, Momentum  # noqa: E402

CAP = 2000          # vocabulary cap so a small model can actually learn
WIN = 64            # context window
STEPS = 600         # identical for every arm
BATCH = 8
EVAL_EVERY = 100
EVAL_N = 32
SEED = 0

ids = np.load("data/chat/prepared_mix_ctrl_honest/ids_v12000.npy", mmap_mode="r")
data = np.asarray(ids[:600000], dtype=np.int64)
data = np.where(data < CAP, data, 1)          # rare tokens -> 1 so adjacency survives

rng_pool = np.random.default_rng(1234)
# train pool from the first 500k tokens, held-out from the last 100k: never overlap
train_starts = rng_pool.integers(0, 500000 - WIN - 2, size=20000)
held_starts = rng_pool.integers(500000, len(data) - WIN - 2, size=200)


def window(starts, i):
    s = starts[i]
    x = data[s:s + WIN]
    y = data[s + 1:s + WIN + 1]
    return x, y


def batch_of(starts, idxs):
    xs, ys = [], []
    for i in idxs:
        x, y = window(starts, int(i))
        xs.append(x)
        ys.append(y)
    return np.stack(xs), np.stack(ys)


def heldout_loss(lm):
    tot = 0.0
    for i in range(0, EVAL_N, BATCH):
        x, y = batch_of(held_starts, range(i, min(i + BATCH, EVAL_N)))
        lg, _ = lm.forward(x)
        z = lg - lg.max(axis=-1, keepdims=True)
        logp = z - np.log(np.exp(z).sum(axis=-1, keepdims=True))
        tot += -np.take_along_axis(logp, y[:, :, None], axis=-1).mean()
    return tot / (EVAL_N / BATCH)


def run_arm(name, mode):
    rng = np.random.default_rng(SEED)
    lm = GlassLM(CAP, d=128, layers=2, n_heads=4, d_mlp=512, T=WIN, seed=SEED, emb_rank=0)
    opt = Momentum(lm.p, lr=0.02, momentum=0.9)
    uses = np.zeros(len(train_starts), dtype=np.int32)      # how often each window was trained on
    ema = np.full(len(train_starts), np.log(CAP), dtype=np.float32)  # surprise estimate per window
    curve = []
    t0 = time.time()
    for step in range(1, STEPS + 1):
        if mode == "random":
            idxs = rng.integers(0, len(train_starts), size=BATCH)
        elif mode == "novelty":
            # uniform among the least-used windows: dedupe only
            order = np.argsort(uses, kind="stable")[: len(train_starts) // 4]
            idxs = rng.choice(order, size=BATCH, replace=False)
        else:  # self-sense
            # prefer windows in a learnable surprise band, weighted by novelty
            lo, hi = np.percentile(ema, 40), np.percentile(ema, 92)   # drop known (bottom) and noise (top)
            band = np.where((ema >= lo) & (ema <= hi))[0]
            if len(band) < BATCH:
                band = np.arange(len(train_starts))
            fresh = band[np.argsort(uses[band], kind="stable")[: max(BATCH * 8, 64)]]
            idxs = rng.choice(fresh, size=BATCH, replace=False)
        x, y = batch_of(train_starts, idxs)
        loss, acc, grads = lm.loss_and_grads(x, y, unk=-1)
        opt.step(grads)
        uses[idxs] += 1
        ema[idxs] = 0.7 * ema[idxs] + 0.3 * loss          # running surprise per window
        if step % EVAL_EVERY == 0:
            hl = heldout_loss(lm)
            curve.append((step, float(loss), float(acc), float(hl)))
            print("  %-9s step %4d  train loss %.4f  tok acc %5.1f%%  HELD-OUT %.4f  %.0fs"
                  % (name, step, loss, 100 * acc, hl, time.time() - t0), flush=True)
    return curve


print("=== SELF-SENSE: can the model pick its own training data? %s ===" % time.strftime("%Y-%m-%d %H:%M:%S"))
print("vocab %d | window %d | steps %d | batch %d | held-out windows %d (never trained on)"
      % (CAP, WIN, STEPS, BATCH, EVAL_N))
print("random-guess loss for this vocabulary: %.3f (ln %d)" % (np.log(CAP), CAP))
print()
results = {}
for name, mode in [("random", "random"), ("novelty", "novelty"), ("self-sense", "selfsense")]:
    print("--- arm %s ---" % name, flush=True)
    results[name] = run_arm(name, mode)
    print()

print("=== VERDICT ===")
print("  arm          final held-out loss   vs random")
base = results["random"][-1][3]
for name in ("random", "novelty", "self-sense"):
    hl = results[name][-1][3]
    print("  %-11s  %.4f              %+.4f" % (name, hl, hl - base))
best = min(("random", "novelty", "self-sense"), key=lambda k: results[k][-1][3])
gain = base - results[best][-1][3]
if best == "self-sense" and gain > 0.02:
    print("\nOUTCOME: SELF_SENSE_WORKS - %s beat random by %.4f held-out loss at equal steps" % (best, gain))
elif best == "novelty" and gain > 0.02:
    print("\nOUTCOME: NOVELTY_ONLY - deduplication alone explains the gain (%.4f); the surprise band adds nothing" % gain)
else:
    print("\nOUTCOME: NO_GAIN - selection did not beat random at this scale. The idea fails here; reported as a failure.")
json.dump({k: v for k, v in results.items()}, open("lens/runs/SELF-SENSE.json", "w"), indent=1)
print("\nsaved lens/runs/SELF-SENSE.json")
