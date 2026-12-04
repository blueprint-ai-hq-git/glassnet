#!/usr/bin/env python3
"""Numerical verification of the rmsnorm op.

Project rule: no hand-written backward pass is trusted before a numerical check. The engine stores
float32 (see lens/backend), so a finite difference inside the engine at eps=1e-6 measures float32
quantisation rather than the derivative -- the FIRST version of this script did exactly that and
"failed" an op whose formula was right. The fix is to compute the reference gradient in plain NumPy
float64, where the forward pass is evaluated exactly, and compare it to the engine's analytic gradient.
The only float32 involvement left is the engine's own arithmetic, which is a ~1e-7 relative effect.

Checked quantities:
  dL/dx  and  dL/dg  for  L = sum(rmsnorm(x, g)^2)
  where rmsnorm(x, g) = x / sqrt(mean(x^2) + eps) * g   (per row)
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "lens"))

from lens import tensor as T  # noqa: E402

EPS_NORM = 1e-6


def ref_loss(x, g, eps=EPS_NORM):
    """The same computation, in float64, with no engine involved."""
    r = 1.0 / np.sqrt(np.mean(x * x, axis=1, keepdims=True) + eps)
    y = x * r * g
    return float(np.sum(y * y))


def main():
    T.set_device("cpu")
    rng = np.random.default_rng(0)
    N, D = 5, 7
    x0 = rng.standard_normal((N, D)) * 3.0
    g0 = rng.standard_normal(D) * 0.5 + 1.0

    # analytic, from the engine
    x = T.Tensor(x0.copy(), requires_grad=True)
    g = T.Tensor(g0.copy(), requires_grad=True)
    y = T.rmsnorm(x, g)
    T.sum_all(T.mul(y, y)).backward()
    ax = np.asarray(x.grad, dtype=np.float64)
    ag = np.asarray(g.grad, dtype=np.float64)

    # reference, float64 central differences in NumPy
    h = 1e-6
    nx = np.zeros_like(x0)
    for i in range(N):
        for j in range(D):
            xp = x0.copy(); xp[i, j] += h
            xm = x0.copy(); xm[i, j] -= h
            nx[i, j] = (ref_loss(xp, g0) - ref_loss(xm, g0)) / (2 * h)
    ng = np.zeros_like(g0)
    for j in range(D):
        gp = g0.copy(); gp[j] += h
        gm = g0.copy(); gm[j] -= h
        ng[j] = (ref_loss(x0, gp) - ref_loss(x0, gm)) / (2 * h)

    ex = np.abs(ax - nx).max() / max(np.abs(nx).max(), 1e-12)
    eg = np.abs(ag - ng).max() / max(np.abs(ng).max(), 1e-12)
    print("dL/dx : relative error %.3e   (largest reference gradient %.3e)" % (ex, np.abs(nx).max()))
    print("dL/dg : relative error %.3e   (largest reference gradient %.3e)" % (eg, np.abs(ng).max()))
    worst = max(ex, eg)
    print("worst relative error: %.3e   (float32 engine, so ~1e-6 is the floor)" % worst)
    if worst > 1e-4:
        print("VERDICT: FAILED - do not train with rmsnorm")
        return 2
    print("VERDICT: PASSED - the analytic backward matches float64 finite differences")
    return 0


if __name__ == "__main__":
    sys.exit(main())
