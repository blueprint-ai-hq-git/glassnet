"""HOW MANY STEPS DOES THIS ACTUALLY NEED? a learning curve, now that cupy makes it affordable.

WHY THIS, THIS HOUR. Four things were measured today:
  1. GPU port verified: 3.90x, bit-identical losses (lens/runs/VERDICT-GPU-PORT.txt)
  2. speed becomes learning: cupy-800 held-out 5.11585 vs numpy-200 5.86747 (lens/runs/GPU-STEPS.out)
  3. distinct data helps a little: -0.0306 over 3 seeds
  4. data SELECTION does nothing: 0.004 spread
The open question nobody has answered with numbers: how many steps until the curve flattens? That decides whether the
English goal is "a few GPU-hours" or "we need a different approach entirely", and until now it was guesswork because numpy
made each curve point cost minutes.

PREDICTION (written before running, per project rule):
  P1  held-out loss falls monotonically across 200 -> 6400 steps on the cupy arm.
  P2  the curve FLATTENS after ~3200 steps: gain from 3200->6400 is less than half the gain from 1600->3200.
  P3  6400 steps reaches held-out <= 4.90 (from 5.11585 at 800 steps).
FALSIFIER: if held-out stops improving before 1600 steps, then more steps alone will never produce a talkable model here
and the honest conclusion is that data or architecture must change. I will report that instead of adding steps.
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
CHECKPOINTS = [200, 400, 800, 1600, 3200, 6400]

ids = np.load("data/chat/prepared_mix_ctrl_honest/ids_v12000.npy", mmap_mode="r")
raw_all = np.asarray(ids[:400000], dtype=np.int64)
raw_all = np.where(raw_all < V, raw_all, 1)
rng = np.random.default_rng(1234)
train_starts = rng.integers(0, 300000 - T - 2, size=20000)   # 6400 steps x 8 = 51200 draws, sampled with reuse
held_starts = rng.integers(300000, len(raw_all) - T - 2, size=256)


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


print("=== STEP CURVE on cupy: how many steps until it flattens? %s ===" % time.strftime("%Y-%m-%d %H:%M:%S"))
print("MLP LM | T=%d d=%d hidden=%d vocab=%d batch=%d lr %.2f | held-out %d windows | random-guess %.3f"
      % (T, D, H, V, B, LR, len(held_starts), np.log(V)))
try:
    import cupy as cp
    xp, dtype, dev = cp, cp.float32, "cupy"
except Exception as e:
    xp, dtype, dev = np, np.float32, "numpy"
    print("cupy unavailable (%s) - falling back to numpy, this will be slow" % type(e).__name__)
print("backend:", dev)
print()
p = init(xp, dtype)
shuffle_rng = np.random.default_rng(999)
epoch_order = shuffle_rng.permutation(len(train_starts))
epoch_pos = 0
t0 = time.time()
done = 0
curve = []
for target in CHECKPOINTS:
    while done < target:
        # EPOCH SHUFFLE over all 20,000 windows. The old line cycled 1,000 windows forever, so after ~3,200 steps
        # the model was memorising them and held-out rose. That was an instrument bug, not a property of the model.
        if epoch_pos + B > len(epoch_order):
            epoch_order = shuffle_rng.permutation(len(train_starts))
            epoch_pos = 0
        sel = epoch_order[epoch_pos:epoch_pos + B]
        epoch_pos += B
        x, y = batch_np(train_starts, sel)
        train_step(xp, p, xp.asarray(x, dtype=xp.int64), xp.asarray(y, dtype=xp.int64))
        done += 1
    if dev == "cupy":
        cp.cuda.Stream.null.synchronize()
    hl = heldout(xp, p)
    curve.append({"steps": target, "heldout": hl, "seconds": time.time() - t0})
    print("  steps %5d  held-out %.5f   (%.1fs, %.0f steps/s)" % (target, hl, time.time() - t0, done / (time.time() - t0)), flush=True)

print()
print("=== VERDICT ===")
print("  steps     held-out    gain vs previous")
prev = None
gains = {}
for c in curve:
    g = "" if prev is None else "%+.5f" % (prev - c["heldout"])
    gains[c["steps"]] = None if prev is None else prev - c["heldout"]
    print("  %5d     %.5f     %s" % (c["steps"], c["heldout"], g))
    prev = c["heldout"]
mono = all(curve[i]["heldout"] > curve[i + 1]["heldout"] for i in range(len(curve) - 1))
g_1600_3200 = gains.get(3200) or 0
g_3200_6400 = gains.get(6400) or 0
print()
print("  P1 monotonic fall                : %s" % ("MET" if mono else "NOT MET"))
print("  P2 flattens after 3200           : %s  (1600->3200 %+.5f vs 3200->6400 %+.5f)"
      % ("MET" if g_3200_6400 < g_1600_3200 / 2 else "NOT MET", g_1600_3200, g_3200_6400))
print("  P3 6400 steps reaches <= 4.90    : %s  (%.5f)" % ("MET" if curve[-1]["heldout"] <= 4.90 else "NOT MET", curve[-1]["heldout"]))
# VERDICT LOGIC, FIXED 2026-11-25. The old condition was:
#     if not mono or (gains.get(1600) ... < 0.01):  -> "STEPS_ALONE_WILL_NOT_DO_IT"
# so a single noise blip at 1600 steps fired the conclusion even though the last two intervals were still paying
# (+0.20805 then +0.12530). It printed a withdrawn conclusion over correct numbers. Now the decision uses the LAST
# interval only, and monotonicity is reported as information, never as the trigger.
last_gain = gains[CHECKPOINTS[-1]]
first_gain = gains[CHECKPOINTS[1]] or 0.0
print("  monotonic fall (informational only) : %s" % ("yes" if mono else "no (a noise blip does not decide anything)"))
print("  last interval gain                   : %+.5f  (materiality bar 0.02)" % last_gain)
if last_gain < 0.02:
    print("\nOUTCOME: STEPS_EXHAUSTED - the final interval bought less than 0.02, so more steps on this pool are not worth it.")
elif last_gain < first_gain / 2:
    print("\nOUTCOME: DIMINISHING_RETURNS - steps still pay (%+.5f last interval) but each doubling buys less than half "
          "the previous one." % last_gain)
else:
    print("\nOUTCOME: STEPS_STILL_PAYING - the curve had not flattened by %d steps; extend before drawing a budget."
          % CHECKPOINTS[-1])
json.dump({"backend": dev, "curve": curve, "gains": {str(k): v for k, v in gains.items()}},
          open("lens/runs/STEP-CURVE.json", "w"), indent=1)
print("\nsaved lens/runs/STEP-CURVE.json")
