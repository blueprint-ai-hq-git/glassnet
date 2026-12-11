#!/usr/bin/env python3
"""gradcheck_decor.py - prove the decorrelation penalty's gradient before using it.

The penalty adds a new custom op with a hand-derived backward. The project rule is that no hand-written gradient is trusted
until it agrees with finite differences, so this checks the concept-layer weights and the patch projection:

  analytic  = the gradient the backward pass produces
  numeric   = central difference of the loss, perturbing one weight at a time

If they disagree, the arm does not run.
"""
import os
import sys

import numpy as np

PROJ = os.environ.get("GLASSNET_PROJ") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJ)

from lens import backend          # noqa: E402
from lens import tensor as T      # noqa: E402
from lens.vision import ImageConcept, VisionNet   # noqa: E402


def concepts():
    return [
        ImageConcept("is_bright", lambda X: np.asarray(X).reshape(-1, 784).mean(1) > 0.5,
                     support=0.5, formula="test"),
        ImageConcept("has_contrast", lambda X: np.asarray(X).reshape(-1, 784).std(1) > 0.25,
                     support=0.5, formula="test"),
        ImageConcept("top_heavy", lambda X: np.asarray(X).reshape(-1, 784)[:, :392].mean(1)
                     > np.asarray(X).reshape(-1, 784)[:, 392:].mean(1), support=0.5, formula="test"),
        ImageConcept("is_symmetric", lambda X: np.abs(np.asarray(X).reshape(-1, 28, 28)
                                                      - np.asarray(X).reshape(-1, 28, 28)[:, :, ::-1]).mean((1, 2)) < 0.12,
                     support=0.5, formula="test"),
    ]


def main():
    f64 = hasattr(T, "set_dtype")
    if f64:
        try:
            T.set_dtype("float64")
        except Exception:
            f64 = False
    lam = float(sys.argv[1]) if len(sys.argv) > 1 else 0.7
    eps = 1e-6 if f64 else 1e-3

    rng = np.random.default_rng(7)
    X = rng.random((10, 784)).astype(np.float32)
    y = rng.integers(0, 3, size=10)
    net = VisionNet(concepts(), 3, d=8, patch=7, image=28, channels=1, seed=0,
                    lam_concept=0.0, lam_decor=lam)
    print("dtype float64 (analytic + numeric): %s | lam_decor %.2f | eps %.0e" % (f64, lam, eps))

    loss, parts = net.loss(X, y)
    print("loss %.8f  parts %s" % (float(backend.to_cpu(loss.data)), {k: round(v, 8) for k, v in parts.items()}))
    loss.backward()

    worst = 0.0
    worst_scaled = 0.0
    for name, p in (("concept.W", net.concept.W), ("patch_proj.W", net.front.proj.W)):
        ana = np.array(backend.to_cpu(p.grad), dtype=np.float64, copy=True)
        num = np.zeros_like(ana)
        base = np.array(backend.to_cpu(p.data), dtype=np.float64, copy=True)
        for idx in np.ndindex(base.shape):
            orig = base[idx]
            p.data[idx] = orig + eps
            lp = float(backend.to_cpu(net.loss(X, y)[0].data))
            p.data[idx] = orig - eps
            lm = float(backend.to_cpu(net.loss(X, y)[0].data))
            p.data[idx] = orig
            num[idx] = (lp - lm) / (2 * eps)
        both = np.maximum(np.maximum(np.abs(ana), np.abs(num)), 1e-8)
        rel = np.abs(ana - num) / both
        worst = max(worst, float(rel.max()))
        scale = max(float(np.abs(num).max()), 1e-8)
        # The honest criterion: absolute error measured against the SIZE of the gradient. Dividing each element by its
        # own magnitude blows up on entries that are legitimately ~0, which says nothing about the backward pass.
        big = np.abs(num) > 1e-3 * scale
        rel_big = float(rel[big].max()) if big.any() else 0.0
        worst_scaled = max(worst_scaled, float(np.abs(ana - num).max()) / scale)
        print("  %-14s max |diff| %.3e  = %.2e of grad scale  |  max rel on real entries %.2e  (%d of %d entries)"
              % (name, float(np.abs(ana - num).max()), float(np.abs(ana - num).max()) / scale,
                 rel_big, int(big.sum()), int(big.size)))

    tol = 1e-6 if f64 else 2e-2
    ok = worst_scaled < tol
    print("\n%s - worst error is %.2e of the gradient scale, tolerance %.0e (unscaled per-element rel: %.1e)"
          % ("PASS" if ok else "FAIL", worst_scaled, tol, worst))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
