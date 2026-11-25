"""DOES 5x MORE DISTINCT DATA KEEP PAYING? (data-scale test) same 25,600 steps, two different distinct-data pools.

WHAT THIS TESTS. lens/runs/STEP-CURVE-LONG.out measured held-out RISING after ~6,400 steps: 5.13246 -> 6.39181 (12,800)
-> 8.61263 (25,600). The sampler bug is fixed in that run (epoch shuffle over all 20,000 windows), so the rise is real.
The arithmetic offered a cause: 25,600 steps x batch 8 = 204,800 draws over 20,000 distinct windows is about 10 epochs, so
the model is fitting windows instead of the task.

IF THAT CAUSE IS RIGHT, growing the pool must remove the rise. Same steps, same model, same seed, same learning rate, same
held-out set. The only change is how many distinct windows exist: 20,000 vs 200,000.

PREDICTION (written before running): 200k vs 1M distinct windows at the SAME 51,200 steps; the 1M arm must beat 200k by >= 0.05 or data volume has saturated too. ORIGINAL DESIGN NOTES:
  P1  pool 20,000 reproduces the rise: held-out at 25,600 is WORSE than at 6,400.
  P2  pool 200,000 does NOT rise: held-out at 25,600 is BETTER than at 6,400.
  P3  at 25,600 steps the 200k pool beats the 20k pool by at least 0.20 held-out loss.
FALSIFIER: if the 200k pool ALSO rises, then data exhaustion is not the cause and something else is (no regularisation,
no weight decay, no early stopping). I will report that and stop claiming data volume is the binding constraint.
"""
import json
import os
import sys
import time

import numpy as np

ROOT = "/run/media/yahya/HARD DISK 4/GlassNet"
sys.path.insert(0, ROOT)
os.chdir(ROOT)

T, D, H, V, B = 64, 128, 512, 2000, 8
LR = 0.05
SEED = 0
STEPS = 51200
MARKS = [25600, 51200]
POOLS = [200000, 1000000]

ids = np.load("data/chat/prepared_mix_ctrl_honest/ids_v12000.npy", mmap_mode="r")
raw = np.asarray(ids[:2200000], dtype=np.int64)
raw = np.where(raw < V, raw, 1)
rng = np.random.default_rng(1234)
held_starts = rng.integers(2000000, len(raw) - T - 2, size=256)
big = rng.integers(0, 2000000 - T - 2, size=max(POOLS))     # one pool, sliced per arm so 20k is a strict subset


def batch_np(starts, idxs):
    x = np.stack([raw[s:s + T] for s in starts[idxs]])
    y = np.array([raw[s + T] for s in starts[idxs]])
    return x, y


def init(xp, dtype):
    r = np.random.default_rng(SEED)
    return {
        "E": xp.asarray(r.standard_normal((V, D)) * 0.02, dtype=dtype),
        "W1": xp.asarray(r.standard_normal((T * D, H)) * (2.0 / (T * D)) ** 0.5, dtype=dtype),
        "b1": xp.zeros(H, dtype=dtype),
        "W2": xp.asarray(r.standard_normal((H, V)) * (2.0 / H) ** 0.5, dtype=dtype),
        "b2": xp.zeros(V, dtype=dtype),
    }


def train_step(xp, p, x, y):
    Bn = x.shape[0]
    flat = p["E"][x].reshape(Bn, T * D)
    z1 = flat @ p["W1"] + p["b1"]
    h1 = xp.maximum(z1, 0)
    logits = h1 @ p["W2"] + p["b2"]
    z = logits - logits.max(axis=1, keepdims=True)
    ex = xp.exp(z)
    prob = ex / ex.sum(axis=1, keepdims=True)
    loss = float(-xp.log(prob[xp.arange(Bn), y] + 1e-12).mean())
    d = prob.copy()
    d[xp.arange(Bn), y] -= 1.0
    d /= Bn
    dW2 = h1.T @ d
    db2 = d.sum(axis=0)
    dz1 = (d @ p["W2"].T) * (z1 > 0)
    dW1 = flat.T @ dz1
    db1 = dz1.sum(axis=0)
    dE = xp.zeros_like(p["E"])
    xp.add.at(dE, x, (dz1 @ p["W1"].T).reshape(Bn, T, D))
    for k, g in (("W1", dW1), ("b1", db1), ("W2", dW2), ("b2", db2), ("E", dE)):
        p[k] = p[k] - LR * g
    return loss


def heldout(xp, p):
    tot, n = 0.0, 0
    for i in range(0, len(held_starts), 32):
        idxs = np.arange(i, min(i + 32, len(held_starts)))
        x, y = batch_np(held_starts, idxs)
        Bn = x.shape[0]
        flat = p["E"][xp.asarray(x, dtype=xp.int64)].reshape(Bn, T * D)
        h1 = xp.maximum(flat @ p["W1"] + p["b1"], 0)
        logits = h1 @ p["W2"] + p["b2"]
        z = logits - logits.max(axis=1, keepdims=True)
        logp = z - xp.log(xp.exp(z).sum(axis=1, keepdims=True))
        yy = xp.asarray(y, dtype=xp.int64)
        tot += float(-xp.take_along_axis(logp, yy[:, None], axis=1).mean()) * Bn
        n += Bn
    return tot / n


print("=== DATA EXHAUSTION TEST %s ===" % time.strftime("%Y-%m-%d %H:%M:%S"))
print("MLP LM | %d steps | batch %d | held-out %d windows | random-guess %.3f" % (STEPS, B, len(held_starts), np.log(V)))
print("only the DISTINCT POOL changes between arms; each arm gets its own fresh model at the same seed")
print()
try:
    import cupy as cp
    xp, dtype, dev = cp, cp.float32, "cupy"
except Exception:
    xp, dtype, dev = np, np.float32, "numpy"
print("backend:", dev)
print()
res = {}
for pool in POOLS:
    starts = big[:pool]
    p = init(xp, dtype)
    srng = np.random.default_rng(999)
    order = srng.permutation(pool)
    pos = 0
    t0 = time.time()
    curve = {}
    done = 0
    for mark in MARKS:
        while done < mark:
            if pos + B > len(order):
                order = srng.permutation(pool)
                pos = 0
            sel = order[pos:pos + B]
            pos += B
            x, y = batch_np(starts, sel)
            train_step(xp, p, xp.asarray(x, dtype=xp.int64), xp.asarray(y, dtype=xp.int64))
            done += 1
        if dev == "cupy":
            cp.cuda.Stream.null.synchronize()
        curve[mark] = heldout(xp, p)
        print("  pool %8s  steps %6d  held-out %.5f   (%.0fs, epochs %.2f)"
              % (format(pool, ","), mark, curve[mark], time.time() - t0, mark * B / pool), flush=True)
    res[pool] = curve
    print()

print("=== VERDICT ===")
for pool in POOLS:
    c = res[pool]
    print("  pool %8s : 6400 %.5f | 12800 %.5f | 25600 %.5f  -> %s"
          % (format(pool, ","), c[6400], c[12800], c[25600],
             "RISES" if c[25600] > c[6400] else "falls"))
r20 = res[POOLS[0]]
r200 = res[POOLS[1]]
p1 = r20[25600] > r20[6400]
p2 = r200[25600] < r200[6400]
p3 = (r20[25600] - r200[25600]) >= 0.20
print()
print("  P1 20k reproduces the rise        : %s (%.5f -> %.5f)" % ("MET" if p1 else "NOT MET", r20[6400], r20[25600]))
print("  P2 200k does not rise             : %s (%.5f -> %.5f)" % ("MET" if p2 else "NOT MET", r200[6400], r200[25600]))
print("  P3 200k beats 20k at 25600 by .20 : %s (%+.5f)" % ("MET" if p3 else "NOT MET", r20[25600] - r200[25600]))
if p1 and p2:
    print("\nOUTCOME: DATA_EXHAUSTION_CONFIRMED - the same step budget collapses on 20k distinct windows and keeps improving "
          "on 200k. Distinct data is the binding constraint, not the optimiser.")
elif p1 and not p2:
    print("\nOUTCOME: DATA_VOLUME_NOT_THE_CAUSE - both pools rise, so exhaustion is not it. Something else is (no weight "
          "decay, no early stopping). The data-volume claim is withdrawn.")
else:
    print("\nOUTCOME: INCONCLUSIVE - the 20k arm did not even reproduce its own rise. Do not claim a cause.")
json.dump({str(k): {str(m): v for m, v in c.items()} for k, c in res.items()},
          open("lens/runs/DATA-SCALE.json", "w"), indent=1)
print("\nsaved lens/runs/DATA-CEILING.json")
