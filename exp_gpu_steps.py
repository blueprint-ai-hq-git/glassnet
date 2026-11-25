"""DOES THE VERIFIED GPU PORT ACTUALLY BUY LEARNING? (equal wall-clock, more steps)

CONTEXT, all measured today in this project:
  * exp_gpu_port.py: numpy 44.3 steps/s vs cupy 172.5 steps/s, final losses BIT IDENTICAL (diff 0.00e+00) -> 3.90x
  * distinct-data replication: mean -0.0306 held-out (std 0.0155) over 3 seeds, real but small
  * self-sense data selection: FAILED (0.004 spread across 3 arms)
So the port is verified faster. Nobody has yet measured whether that speed becomes LEARNING.

THE QUESTION: in the SAME wall-clock time, does the cupy arm - which gets ~4x the steps - reach a lower held-out loss than
the numpy arm? That is the difference between "faster" and "better", and only one of them matters.

DESIGN (one new thing: the number of steps the same wall-clock buys):
  arm numpy-200   200 SGD steps on the numpy backend      (~4.5 s, measured today)
  arm cupy-800    800 SGD steps on the cupy backend       (~4.6 s, measured today)
  arm cupy-200    200 steps on cupy, as a CONTROL that isolates speed from step count
Identical model, identical data order, identical seed, identical learning rate, identical held-out windows.

PREDICTION (written before running):
  P1  cupy-800 beats numpy-200 on held-out loss by at least 0.05
  P2  cupy-800 beats cupy-200 by a similar margin, proving the gain is STEP COUNT and not the backend
  P3  cupy-200 and numpy-200 agree within 1e-3, still confirming equivalence under training
FALSIFIER: if cupy-800 does not beat numpy-200 by at least 0.02, more steps at this size are not buying learning, the GPU
port is only a wall-clock convenience, and I will say exactly that instead of claiming a win.
"""
import json
import os
import time

import numpy as np

ROOT = "/run/media/yahya/HARD DISK 4/GlassNet"
os.chdir(ROOT)

T, D, H, V, B = 64, 128, 512, 2000, 8
LR = 0.05
SEED = 0

ids = np.load("data/chat/prepared_mix_ctrl_honest/ids_v12000.npy", mmap_mode="r")
raw_all = np.asarray(ids[:400000], dtype=np.int64)
raw_all = np.where(raw_all < V, raw_all, 1)
# train windows from the first 300k tokens; held-out from the last 100k. never overlap.
rng = np.random.default_rng(1234)
train_starts = rng.integers(0, 300000 - T - 2, size=10000)   # 800 steps x batch 8 = 6400 windows needed
held_starts = rng.integers(300000, len(raw_all) - T - 2, size=128)


def batch_np(starts, idxs):
    x = np.stack([raw_all[s:s + T] for s in starts[idxs]])
    y = np.array([raw_all[s + T] for s in starts[idxs]])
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


def run(xp, name, steps, dtype):
    p = init(xp, dtype)
    t0 = time.time()
    for s in range(steps):
        x, y = batch_np(train_starts, np.arange(s * B, (s + 1) * B))
        train_step(xp, p, xp.asarray(x, dtype=xp.int64), xp.asarray(y, dtype=xp.int64))
    if hasattr(xp, "cuda"):
        xp.cuda.Stream.null.synchronize()
    dt = time.time() - t0
    hl = heldout(xp, p)
    print("  %-11s %4d steps in %5.2fs -> %.1f steps/s | HELD-OUT %.5f" % (name, steps, dt, steps / dt, hl), flush=True)
    return {"steps": steps, "seconds": dt, "steps_per_s": steps / dt, "heldout": hl}


print("=== DOES 3.9x SPEED BECOME LEARNING? %s ===" % time.strftime("%Y-%m-%d %H:%M:%S"))
print("MLP LM | T=%d d=%d hidden=%d vocab=%d batch=%d lr %.2f | held-out windows %d (never trained)"
      % (T, D, H, V, B, LR, len(held_starts)))
print()
res = {}
print("numpy backend:")
res["numpy_200"] = run(np, "numpy-200", 200, np.float32)
print()
try:
    import cupy as cp
    print("cupy backend:")
    res["cupy_200"] = run(cp, "cupy-200", 200, cp.float32)
    res["cupy_800"] = run(cp, "cupy-800", 800, cp.float32)
except Exception as e:
    print("cupy UNAVAILABLE -> %s: %s" % (type(e).__name__, str(e)[:150]))
print()
print("=== VERDICT ===")
for k, v in res.items():
    print("  %-10s steps %4d  %.2fs  held-out %.5f" % (k, v["steps"], v["seconds"], v["heldout"]))
if "cupy_800" in res:
    d_speed = res["numpy_200"]["heldout"] - res["cupy_800"]["heldout"]
    d_steps = res["cupy_200"]["heldout"] - res["cupy_800"]["heldout"]
    d_equiv = abs(res["numpy_200"]["heldout"] - res["cupy_200"]["heldout"])
    print("\n  P1 cupy-800 vs numpy-200 : %+.5f  (bar 0.05)  -> %s" % (d_speed, "MET" if d_speed >= 0.05 else "NOT MET"))
    print("  P2 cupy-800 vs cupy-200  : %+.5f  (gain is step count, not backend) -> %s" % (d_steps, "MET" if d_steps > 0.02 else "NOT MET"))
    print("  P3 equivalence at 200    : %.2e  -> %s" % (d_equiv, "CONFIRMED" if d_equiv <= 1e-3 else "BROKEN"))
    if d_speed >= 0.05 and d_steps > 0.02:
        print("\nOUTCOME: SPEED_BECOMES_LEARNING - %.5f lower held-out in the same wall-clock, and the control shows the gain "
              "is step count (P2), not the backend." % d_speed)
    elif d_speed >= 0.02:
        print("\nOUTCOME: SPEED_PARTLY_BECOMES_LEARNING - %+.5f, below the 0.05 bar but above the 0.02 falsifier. Real, modest." % d_speed)
    else:
        print("\nOUTCOME: SPEED_DOES_NOT_BECOME_LEARNING at this size (%+.5f below the 0.02 falsifier). The port is a "
              "wall-clock convenience, not an accuracy win, and I am not claiming otherwise." % d_speed)
json.dump(res, open("lens/runs/GPU-STEPS.json", "w"), indent=1)
print("\nsaved lens/runs/GPU-STEPS.json")
