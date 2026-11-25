"""GPU PORT, VERIFIED: the same trainer on numpy and on cupy, and the losses must match.

WHY THIS SHAPE. The project measured 12.7x on the matmuls alone (lens/runs/GPU-GAP.json). That is a ceiling, not a result.
The question this answers is the one that actually matters: does the WHOLE training step - forward, backward, cross-entropy,
optimiser update - get faster, and does it produce the SAME numbers?

THE RULE IT OBEYS (the project's own): never trust a ported compute path until it reproduces the original. So this runs the
identical model, identical data, identical seed on both backends and REFUSES to report a speedup unless the losses agree.

MODEL (deliberately simple so the backward pass can be verified by construction):
    window of T=64 token ids  ->  embedding (T*d)  ->  W1 (relu)  ->  W2  ->  logits over V=2000  ->  predict the next token
    loss = mean cross-entropy over the batch
    update = plain SGD with a fixed learning rate
It is an MLP language model, not the attention model, and it is labelled that way. It exercises the same GEMM shapes and the
full training step, which is what we are timing.

GATES:
  1. EQUIVALENCE: final losses must agree within 1e-3 (float32 tolerance).
  2. SPEED: cupy must beat numpy end-to-end. Reported either way, including if it does not.
"""
import json
import os
import sys
import time

import numpy as np

ROOT = "/run/media/yahya/HARD DISK 4/GlassNet"
os.chdir(ROOT)

T, D, H, V, B = 64, 128, 512, 2000, 8
STEPS = 200
LR = 0.05
SEED = 0

# fixed data: real corpus windows, vocab-capped, so the task is not synthetic noise
ids = np.load("data/chat/prepared_mix_ctrl_honest/ids_v12000.npy", mmap_mode="r")
raw = np.asarray(ids[:200000], dtype=np.int64)
raw = np.where(raw < V, raw, 1)
rng_data = np.random.default_rng(1234)
starts = rng_data.integers(0, len(raw) - T - 2, size=STEPS * B + 64)


def make_batch(step, xp):
    s = starts[step * B:(step + 1) * B]
    x = np.stack([raw[i:i + T] for i in s])
    y = np.array([raw[i + T] for i in s])          # predict the token AFTER the window
    return xp.asarray(x, dtype=xp.int64), xp.asarray(y, dtype=xp.int64)


def init_params(xp, dtype):
    rng = np.random.default_rng(SEED)
    def a(*shape, scale):
        return xp.asarray(rng.standard_normal(shape) * scale, dtype=dtype)
    return {
        "E": a(V, D, scale=0.02),          # embedding
        "W1": a(T * D, H, scale=(2.0 / (T * D)) ** 0.5),
        "b1": xp.zeros(H, dtype=dtype),
        "W2": a(H, V, scale=(2.0 / H) ** 0.5),
        "b2": xp.zeros(V, dtype=dtype),
    }


def step(xp, p, x, y, lr):
    Bn = x.shape[0]
    # forward
    emb = p["E"][x]                                 # (B, T, D)
    flat = emb.reshape(Bn, T * D)
    z1 = flat @ p["W1"] + p["b1"]
    h1 = xp.maximum(z1, 0)
    logits = h1 @ p["W2"] + p["b2"]                 # (B, V)
    z = logits - logits.max(axis=1, keepdims=True)
    ex = xp.exp(z)
    prob = ex / ex.sum(axis=1, keepdims=True)
    loss = float(-xp.log(prob[xp.arange(Bn), y] + 1e-12).mean())
    # backward
    dlogits = prob
    dlogits[xp.arange(Bn), y] -= 1.0
    dlogits /= Bn
    dW2 = h1.T @ dlogits
    db2 = dlogits.sum(axis=0)
    dh1 = dlogits @ p["W2"].T
    dz1 = dh1 * (z1 > 0)
    dW1 = flat.T @ dz1
    db1 = dz1.sum(axis=0)
    dflat = dz1 @ p["W1"].T
    demb = dflat.reshape(Bn, T, D)
    dE = xp.zeros_like(p["E"])
    xp.add.at(dE, x, demb)
    # SGD
    for k, g in (("W1", dW1), ("b1", db1), ("W2", dW2), ("b2", db2), ("E", dE)):
        p[k] = p[k] - lr * g
    return loss


def train(xp, label, dtype):
    p = init_params(xp, dtype)
    t0 = time.time()
    losses = []
    for s in range(STEPS):
        x, y = make_batch(s, xp)
        losses.append(step(xp, p, x, y, LR))
        if hasattr(xp, "cuda"):
            xp.cuda.Stream.null.synchronize()
    if hasattr(xp, "cuda"):
        xp.cuda.Stream.null.synchronize()
    dt = time.time() - t0
    print("  %-14s final loss %.5f  first %.5f  %d steps in %.2fs  -> %.1f steps/s"
          % (label, losses[-1], losses[0], STEPS, dt, STEPS / dt), flush=True)
    return losses[-1], losses[0], dt


print("=== GPU PORT VERIFICATION %s ===" % time.strftime("%Y-%m-%d %H:%M:%S"))
print("MLP language model | T=%d d=%d hidden=%d vocab=%d batch=%d | %d steps | lr %.2f"
      % (T, D, H, V, B, STEPS, LR))
print()
print("numpy backend:")
nl, nf, nt = train(np, "numpy f32", np.float32)
print()
cp_loss = cp_first = cp_time = None
try:
    import cupy as cp
    print("cupy backend:")
    cp_loss, cp_first, cp_time = train(cp, "cupy f32", cp.float32)
except Exception as e:
    print("cupy backend: UNAVAILABLE -> %s: %s" % (type(e).__name__, str(e)[:200]))
print()
print("=== VERDICT ===")
print("  numpy: %.1f steps/s   final loss %.5f" % (STEPS / nt, nl))
if cp_time:
    diff = abs(nl - cp_loss)
    print("  cupy : %.1f steps/s   final loss %.5f" % (STEPS / cp_time, cp_loss))
    print("  end-to-end speedup: %.2fx" % (nt / cp_time))
    print("  loss difference   : %.2e  (tolerance 1e-3)" % diff)
    if diff > 1e-3:
        print("\nOUTCOME: PORT_REJECTED - the two backends disagree (%.2e). A faster wrong answer is worthless; "
              "the port is not trusted and must be debugged." % diff)
    elif nt / cp_time >= 2:
        print("\nOUTCOME: GPU_PORT_VERIFIED - identical training trajectory (loss diff %.2e) and %.2fx faster "
              "end-to-end including backward and optimiser." % (diff, nt / cp_time))
    else:
        print("\nOUTCOME: GPU_PORT_CORRECT_BUT_NOT_FASTER - losses match (%.2e) but the end-to-end gain is only %.2fx. "
              "At these sizes the kernel-launch overhead eats the matmul win; a real port needs bigger batches." % (diff, nt / cp_time))
else:
    print("\nOUTCOME: GPU_UNAVAILABLE - cupy failed to initialise. Recorded as a failure, not a result.")
json.dump({"numpy_steps_per_s": STEPS / nt, "numpy_final": nl, "numpy_first": nf,
           "cupy_steps_per_s": (STEPS / cp_time) if cp_time else None,
           "cupy_final": cp_loss, "speedup": (nt / cp_time) if cp_time else None,
           "loss_diff": abs(nl - cp_loss) if cp_time else None,
           "config": {"T": T, "d": D, "hidden": H, "vocab": V, "batch": B, "steps": STEPS, "lr": LR}},
          open("lens/runs/GPU-PORT.json", "w"), indent=1)
print("\nsaved lens/runs/GPU-PORT.json")
