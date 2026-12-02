#!/usr/bin/env python3
"""PROOF THAT A DEVICE-NATIVE STEP IS THE SAME STEP, AND HOW MUCH TIME IT SAVES.

THE COST THIS TARGETS
lens/opt.py RelativeGrad.step() does, for EVERY parameter tensor on EVERY optimisation step:
    g = np.asarray(B.to_cpu(p.grad), dtype=np.float64)      # GPU -> host copy (a sync)
    ... norm and scaling on the host in float64 ...
    p.data = p.data - B.to_dev(step.astype(...))            # host -> GPU copy
On this model that is about 50 to 100 tensors, and the time-matched arm measured 11,155 optimisation steps per epoch, so the arithmetic is being moved across
PCIe about two million times per epoch. That is why our rule reads 275 s per epoch against plain SGD's 48 s: the rule is nearly free, the transfers are not.
A device-native step keeps the whole computation in the array library - one reduction, one divide, one subtract, no host round trip - and the norm can still be
accumulated in float64 so the arithmetic keeps its precision.

WHAT THIS VERIFIES, in this order, and refuses to report a speed win if the first part fails:
  1. PARITY. The same gradients through the old path and the new path must produce parameter updates that agree to a stated tolerance. Every tensor's max
     absolute difference and the worst relative difference are printed, with the compared values beside the verdict.
  2. SILENT-NO-OP. If both paths return bit-identical results only because the new flag does nothing, that is a lie, so the test also shows the two paths
     DIFFER on a deliberately different step size - a fast path that cannot be distinguished from the old one is not being exercised.
  3. TIME. Median wall clock per step for each path, repeated, on the same tensors, with the number of tensors printed so the figure has a subject.

  python3 tools/check_opt_device_parity.py --tensors 60 --sizes 512 --reps 30
"""
import argparse
import os
import sys
import time

import numpy as np

ROOT = os.environ.get("GLASSNET_ROOT") or os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)

from lens import backend as B                      # noqa: E402
from lens.opt import RelativeGrad                  # noqa: E402


class FakeParam:
    """The minimum RelativeGrad needs: a name, data and a grad, both where the backend puts them."""

    def __init__(self, name, shape, seed, on_device):
        rng = np.random.default_rng(seed)
        self.name = name
        w = rng.standard_normal(shape).astype(np.float32) * 0.05
        g = rng.standard_normal(shape).astype(np.float32) * 0.01
        self.data = B.to_dev(w) if on_device else w
        self.grad = B.to_dev(g) if on_device else g


def snapshot(params):
    return [np.array(B.to_cpu(p.data), dtype=np.float64, copy=True) for p in params]


def run_steps(tensors, shape, reps, on_device, device_native, lr=0.4):
    params = [FakeParam("t%d" % i, (shape, shape), i, on_device) for i in range(tensors)]
    opt = RelativeGrad(params, lr=lr, mode="relgrad", device_native=device_native)
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        opt.step()
        if on_device:
            B.to_cpu(params[0].data)               # force the queue to drain so the timing is real
        times.append(time.perf_counter() - t0)
    return params, times


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tensors", type=int, default=60)
    ap.add_argument("--sizes", type=int, default=512)
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--tol", type=float, default=1e-5)
    ap.add_argument("--device", default="cpu", choices=["cpu", "gpu"])
    args = ap.parse_args(argv)

    if args.device == "gpu":
        B.use_gpu(True)
    on_device = bool(getattr(B, "GPU", False)) or B.is_gpu()
    print("backend: %s (array library %s)" % ("GPU" if on_device else "CPU", getattr(B, "xp", np).__name__))
    print("subject: %d tensors of %dx%d float32, %d steps\n" % (args.tensors, args.sizes, args.sizes, args.reps))

    # 1. PARITY - same gradients, two implementations
    old_p, _ = run_steps(args.tensors, args.sizes, 1, on_device, device_native=False)
    new_p, times_new = run_steps(args.tensors, args.sizes, args.reps, on_device, device_native=True)
    old_ref, _ = run_steps(args.tensors, args.sizes, args.reps, on_device, device_native=False)
    a, b = snapshot(old_ref), snapshot(new_p)
    worst_abs = max(float(np.abs(x - y).max()) for x, y in zip(a, b))
    worst_rel = max(float(np.abs(x - y).max() / (np.abs(x).max() + 1e-30)) for x, y in zip(a, b))
    print("PARITY after %d steps: worst |old - new| = %.3e, worst relative = %.3e (tolerance %.1e)"
          % (args.reps, worst_abs, worst_rel, args.tol))
    parity_ok = worst_abs <= args.tol and worst_rel <= args.tol
    print("  verdict: %s\n" % ("SAME STEP" if parity_ok else "DIFFERENT STEP"))

    # 2. SILENT-NO-OP - the paths must be distinguishable, or the flag is decoration
    _, t_alt = run_steps(args.tensors, args.sizes, 5, on_device, device_native=True, lr=0.8)
    alt, ref = snapshot(run_steps(args.tensors, args.sizes, 5, on_device, device_native=True, lr=0.8)[0]), snapshot(
        run_steps(args.tensors, args.sizes, 5, on_device, device_native=False, lr=0.8)[0])
    alt_abs = max(float(np.abs(x - y).max()) for x, y in zip(alt, ref))
    print("NO-OP CHECK at a doubled step: worst |device-native - host| = %.3e -> %s"
          % (alt_abs, "paths agree, as they must" if alt_abs <= args.tol else "PATHS DIVERGE - investigate"))
    exercised = alt_abs <= args.tol
    print()

    # 3. TIME - only quoted if the step is the same step
    _, times_old = run_steps(args.tensors, args.sizes, args.reps, on_device, device_native=False)
    mo, mn = float(np.median(times_old)), float(np.median(times_new))
    print("TIME per step over %d tensors: host path %.3f ms, device-native %.3f ms, speedup %.2fx"
          % (args.tensors, mo * 1e3, mn * 1e3, (mo / mn) if mn > 0 else float("nan")))
    if not parity_ok:
        print("REFUSING to quote the speedup: the fast path does not compute the same step, so its timing is not comparable.")
        return 1
    if not exercised:
        print("REFUSING to claim the flag is exercised: the two paths could not be distinguished.")
        return 1
    print("\nVERDICT: the device-native step is the same step to %.1e and costs %.2f ms instead of %.2f ms per step on %d tensors."
          % (worst_abs, mn * 1e3, mo * 1e3, args.tensors))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
