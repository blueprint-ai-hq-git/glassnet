"""CAPACITY TEST: with the step budget exhausted, does a WIDER model use the same data better?

WHY THIS, NOW. Measured today, in order:
  * distinct data is the binding constraint (controlled: 20k pool rises to 7.64552, 200k pool falls to 4.20032)
  * the 200k pool then flattens on steps: 4.18790 -> 4.15636 -> 4.14550 over 25,600 extra steps (gain 0.042, and the
    interval gains collapse 0.0315 -> 0.0109)
So more steps on the same data is nearly spent as a lever. The next question in the ladder is capacity: is 4.14 the ceiling
of THIS MODEL, or of the DATA? If a wider model on the SAME pool and SAME steps reaches a lower held-out, capacity was the
next constraint. If it does not, the model size is not what is limiting us and data stays the only lever.

DESIGN (one new thing: model width):
  arm narrow   d=128, hidden=512,  params ~1.05M
  arm wide     d=256, hidden=1024, params ~4.2M
Identical pool (200,000 distinct windows), identical step budget (51,200), identical seed, identical learning rate,
identical held-out set (256 windows never trained).

PREDICTION (written before running):
  P1 the wide arm reaches a lower held-out loss at 51,200 steps.
  P2 the gain is at least 0.05, i.e. it moves the curve by more than one extra doubling of steps would (0.042).
FALSIFIER: if the wide arm is no better (gain < 0.02), capacity is NOT the constraint either, and the honest conclusion is
that the ceiling here is set by the data and the task, not by how big the network is.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = "/run/media/yahya/HARD DISK 4/GlassNet"
sys.path.insert(0, ROOT)
os.chdir(ROOT)

T, V, B, LR, SEED = 64, 2000, 8, 0.05, 0
POOL, STEPS, MARKS = 200000, 51200, [25600, 51200]

ap = argparse.ArgumentParser()
ap.add_argument("--d", type=int, default=128)
ap.add_argument("--hidden", type=int, default=512)
a = ap.parse_args()
D, H = a.d, a.hidden

ids = np.load("data/chat/prepared_mix_ctrl_honest/ids_v12000.npy", mmap_mode="r")
raw = np.asarray(ids[:800000], dtype=np.int64)
raw = np.where(raw < V, raw, 1)
rng = np.random.default_rng(1234)
held_starts = rng.integers(700000, len(raw) - T - 2, size=256)
starts = rng.integers(0, 700000 - T - 2, size=POOL)


def batch_np(idxs, pool=None):
    """TWELFTH INSTRUMENT BUG, FIXED 2026-11-25: this used to index the TRAINING array unconditionally, so heldout()
    measured the first 256 TRAINING windows and reported them as held-out. The capacity run's numbers (3.83 -> 2.85)
    were training loss, not generalisation, and its verdict is void. The pool must be passed explicitly."""
    src = starts if pool is None else pool
    x = np.stack([raw[s:s + T] for s in src[idxs]])
    y = np.array([raw[s + T] for s in src[idxs]])
    return x, y


try:
    import cupy as cp
    xp, dtype, dev = cp, cp.float32, "cupy"
except Exception:
    xp, dtype, dev = np, np.float32, "numpy"


def init():
    r = np.random.default_rng(SEED)
    return {
        "E": xp.asarray(r.standard_normal((V, D)) * 0.02, dtype=dtype),
        "W1": xp.asarray(r.standard_normal((T * D, H)) * (2.0 / (T * D)) ** 0.5, dtype=dtype),
        "b1": xp.zeros(H, dtype=dtype),
        "W2": xp.asarray(r.standard_normal((H, V)) * (2.0 / H) ** 0.5, dtype=dtype),
        "b2": xp.zeros(V, dtype=dtype),
    }


def train_step(p, x, y):
    Bn = x.shape[0]
    flat = p["E"][x].reshape(Bn, T * D)
    z1 = flat @ p["W1"] + p["b1"]
    h1 = xp.maximum(z1, 0)
    logits = h1 @ p["W2"] + p["b2"]
    z = logits - logits.max(axis=1, keepdims=True)
    ex = xp.exp(z)
    prob = ex / ex.sum(axis=1, keepdims=True)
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


def heldout(p):
    tot, n = 0.0, 0
    for i in range(0, len(held_starts), 32):
        idxs = np.arange(i, min(i + 32, len(held_starts)))
        x, y = batch_np(idxs, held_starts)   # <- the held-out pool, not starts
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


params = V * D + T * D * H + H + H * V + V
print("=== CAPACITY TEST d=%d hidden=%d (%s params) backend=%s %s ==="
      % (D, H, format(params, ","), dev, time.strftime("%H:%M:%S")))
p = init()
srng = np.random.default_rng(999)
order = srng.permutation(POOL)
pos, done, t0 = 0, 0, time.time()
curve = {}
for mark in MARKS:
    while done < mark:
        if pos + B > len(order):
            order = srng.permutation(POOL)
            pos = 0
        sel = order[pos:pos + B]
        pos += B
        x, y = batch_np(sel)
        train_step(p, xp.asarray(x, dtype=xp.int64), xp.asarray(y, dtype=xp.int64))
        done += 1
    if dev == "cupy":
        cp.cuda.Stream.null.synchronize()
    curve[mark] = heldout(p)
    print("  steps %6d  held-out %.5f   (%.0fs)" % (mark, curve[mark], time.time() - t0), flush=True)
json.dump({"d": D, "hidden": H, "params": params, "curve": {str(k): v for k, v in curve.items()}, "backend": dev},
          open("lens/runs/CAPACITY_d%d.json" % D, "w"), indent=1)
print("saved lens/runs/CAPACITY_d%d.json" % D)
