"""GPU GAP: how much faster would the GPU actually make OUR training shapes?

WHY THIS EXISTS. The project's own logs say the card sits at 7-10% utilisation during "GPU" runs, because the training
loop is numpy. Before spending a day porting, measure the ceiling: run the exact matrix multiplies our model performs,
at our exact shapes, on numpy and on cupy, and report the ratio.

WHAT IT MEASURES (GEMM only, honestly labelled as such): one training step of our model is dominated by these matmuls:
    [B*T, d] @ [d, d]        attention projections   (q, k, v, o)
    [B*T, d] @ [d, d_mlp]    feed-forward expand
    [B*T, d_mlp] @ [d_mlp, d] feed-forward contract
    [B, T, T] @ [B, T, d]    attention application
    [B*T, d] @ [d, V]        output head
with B=8, T=64, d=128, d_mlp=512, V=2000.

WHAT IT DOES NOT MEASURE: elementwise ops, softmax, layernorm, optimiser. Those add overhead on GPU (kernel launches) and
will eat into the ratio. So this is the OPTIMISTIC ceiling, and the report says so. A real port will land below it.

ALSO MEASURED: float32 vs float64 on CPU, because a numpy loop quietly running float64 is half speed for no benefit.
"""
import json
import os
import time

import numpy as np

B, T, D, DMLP, V = 8, 64, 128, 512, 2000
REPEATS = 30


def make_arrays(xp, dtype):
    rng = np.random.default_rng(0)
    def a(*shape):
        return xp.asarray(rng.standard_normal(shape) * 0.02, dtype=dtype)
    return {
        "x": a(B * T, D), "wq": a(D, D), "w1": a(D, DMLP), "w2": a(DMLP, D),
        "wout": a(D, V), "att": a(B, T, T), "v": a(B, T, D),
    }


def one_step(xp, ar):
    h = ar["x"] @ ar["wq"]
    h = xp.maximum(h @ ar["w1"], 0) @ ar["w2"]
    o = ar["att"] @ ar["v"]
    logits = h @ ar["wout"]
    return float(xp.asarray(logits).sum()), o.shape


def bench(xp, dtype, label):
    ar = make_arrays(xp, dtype)
    one_step(xp, ar)                                   # warm up (JIT, memory pool)
    if hasattr(xp, "cuda"):
        xp.cuda.Stream.null.synchronize()
    t0 = time.time()
    for _ in range(REPEATS):
        one_step(xp, ar)
    if hasattr(xp, "cuda"):
        xp.cuda.Stream.null.synchronize()
    dt = (time.time() - t0) / REPEATS
    print("  %-22s %.4f s/step   (%.1f steps/s)" % (label, dt, 1.0 / dt), flush=True)
    return dt


print("=== GPU GAP at OUR shapes: B=%d T=%d d=%d d_mlp=%d V=%d ===" % (B, T, D, DMLP, V))
print()
print("CPU (numpy):")
cpu32 = bench(np, np.float32, "numpy float32")
cpu64 = bench(np, np.float64, "numpy float64")
print()
gpu32 = None
try:
    import cupy as cp
    print("GPU (cupy):")
    print("  device:", cp.cuda.Device(0).mem_info, "bytes (free, total)")
    gpu32 = bench(cp, cp.float32, "cupy float32")
except Exception as e:
    print("GPU (cupy): UNAVAILABLE -> %s: %s" % (type(e).__name__, str(e)[:160]))
print()
print("=== VERDICT ===")
print("  numpy float32 : %.4f s/step" % cpu32)
print("  numpy float64 : %.4f s/step  (%.2fx slower than float32)" % (cpu64, cpu64 / cpu32))
if gpu32:
    speedup = cpu32 / gpu32
    print("  cupy float32  : %.4f s/step  -> %.1fx faster than numpy float32" % (gpu32, speedup))
    if speedup >= 5:
        print("\nOUTCOME: GPU_PORT_WORTH_IT - %.1fx on the matmuls at our shapes. Port the loop." % speedup)
    elif speedup >= 2:
        print("\nOUTCOME: GPU_PORT_MODEST - %.1fx on matmuls only. Elementwise overhead may eat much of it; port but "
              "expect less than this ceiling." % speedup)
    else:
        print("\nOUTCOME: GPU_PORT_NOT_WORTH_IT - only %.1fx on the matmuls at d=128. Our layers are too small to "
              "saturate the card; the answer is more distinct data, not a device change." % speedup)
else:
    print("\nOUTCOME: GPU_UNAVAILABLE - cupy did not initialise. Recorded as a failure, not a result.")
json.dump({"numpy_f32": cpu32, "numpy_f64": cpu64, "cupy_f32": gpu32,
           "speedup": (cpu32 / gpu32) if gpu32 else None,
           "shapes": {"B": B, "T": T, "d": D, "d_mlp": DMLP, "V": V}},
          open("lens/runs/GPU-GAP.json", "w"), indent=1)
print("\nsaved lens/runs/GPU-GAP.json")
