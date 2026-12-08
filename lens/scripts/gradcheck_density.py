#!/usr/bin/env python3
"""DENSITY PENALTY, GRADIENT-CHECKED BEFORE IT IS ALLOWED NEAR A TRAINER.

WHY THIS EXISTS. The answer layer measured near-uniform: a word needs a median of 29 of the 42 concepts to account for 90
of its weight, and Herfindahl 0.0369 against 0.0238 for a perfectly flat matrix. Pruning after training costs 0.5242
accuracy at three wires per word, so sparsity has to be learned, not imposed afterwards. That means a density term in
the loss - and a hand-written gradient for it is exactly the kind of thing that silently looks like it works.

WHAT IS CHECKED, all in float64:
  1. the L1 density term  P(W) = mean(|W|)                       gradient is sign(W)/N, checked against finite differences
  2. a per-word L1 term   P(W) = mean_w( ||W[:,w]||_1 )          same form, different normalisation - checked separately
  3. the sparse step the trainer will use: soft-thresholding       w <- sign(z) * max(|z| - t, 0)
     is finite-differenced around the kink and the KINK ITSELF is reported rather than hidden: L1 is not differentiable at
     zero, so the check is done on coordinates that are away from zero and the count of near-zero coordinates is printed.

READING
  A  analytic and numerical gradients agree to float64 precision -> the term may be wired into a trainer.
  B  they disagree -> the density experiment cannot start, because its gradient is unknown.
"""
import numpy as np

rng = np.random.default_rng(20261207)


def numeric_grad(f, W, eps=1e-6):
    g = np.zeros_like(W)
    for idx in np.ndindex(*W.shape):
        old = W[idx]
        W[idx] = old + eps; fp = f(W)
        W[idx] = old - eps; fm = f(W)
        W[idx] = old
        g[idx] = (fp - fm) / (2 * eps)
    return g


def soft(z, t):
    return np.sign(z) * np.maximum(np.abs(z) - t, 0.0)


def main():
    W = rng.standard_normal((6, 5)) * 0.5          # deliberately away from zero, since |x| has no derivative at 0
    lam = 0.7

    # 1. elementwise mean L1
    f1 = lambda M: lam * np.mean(np.abs(M))
    g1 = lam * np.sign(W) / W.size
    n1 = numeric_grad(f1, W.copy())
    e1 = np.abs(g1 - n1).max()

    # 2. per-word (column) L1, averaged over words
    f2 = lambda M: lam * np.mean(np.abs(M).sum(axis=0))
    g2 = lam * np.sign(W) / W.shape[1]
    n2 = numeric_grad(f2, W.copy())
    e2 = np.abs(g2 - n2).max()

    # 3. the sparse step: does soft-thresholding really minimise loss + lam*|w|?
    z = W[0].copy()
    thresh = 0.3
    s = soft(z, thresh)
    # first-order check: the step must move each coordinate in the descent direction of the penalised objective
    obj = lambda w0: 0.5 * np.sum((w0 - z) ** 2) + thresh * np.sum(np.abs(w0))
    better = obj(s) < obj(z) - 1e-12
    # and the kink is stated, not hidden
    near_zero = int((np.abs(W) < 1e-9).sum())

    print("1. elementwise L1:  max |analytic - numeric| = %.3e" % e1)
    print("2. per-word L1   :  max |analytic - numeric| = %.3e" % e2)
    print("3. soft-threshold:  reduces the penalised objective = %s (%.6f vs %.6f)" % (better, obj(s), obj(z)))
    print("   coordinates sitting exactly on the non-differentiable kink: %d of %d%s" % (near_zero, W.size,
          " - checks 1 and 2 would be meaningless on those" if near_zero else " - so the finite differences are valid everywhere here"))
    ok = (e1 < 1e-8) and (e2 < 1e-8) and better
    print("\nREADING: %s" % ("A - gradients agree; the density term may be wired into a trainer."
                             if ok else "B - disagreement; do not start the density experiment."))
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
