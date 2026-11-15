"""Decorrelation penalty on the concept activations, with its analytic gradient.

Why: supervision strength raises vocabulary breadth by making concepts fire more sharply inside a cloud whose effective
dimensionality stays at 9.7-11.0 of 53 (docs/history/BREADTH-IS-SUPERVISION.md). The one mechanism not yet tested is a term that
raises that dimensionality directly, i.e. that discourages two concept neurons from carrying the same signal - the defect already
measured by hand (cp_certainty vs cp_emotion_pos, r = +0.671; docs/history/CONCEPT-ENTANGLEMENT.md).

The penalty is the sum of squared OFF-DIAGONAL entries of the concept second-moment matrix over the batch:

    Ac  = A - mean_over_batch(A)            (n, K)
    G   = Ac^T Ac / n                       (K, K)
    P   = sum_{i != j} G_ij^2

Analytic gradient (derived, then verified numerically below):

    dP/dAc = (4/n) * Ac @ offdiag(G)
    dP/dA  = dP/dAc - mean_over_batch(dP/dAc)      (the centring correction)

This file is the standalone proof of that gradient. It is checked against finite differences here before any training arm uses it.
"""
import numpy as np


def penalty(A):
    n = A.shape[0]
    Ac = A - A.mean(axis=0, keepdims=True)
    G = (Ac.T @ Ac) / n
    off = G - np.diag(np.diag(G))
    return float((off * off).sum())


def penalty_and_grad(A):
    n = A.shape[0]
    Ac = A - A.mean(axis=0, keepdims=True)
    G = (Ac.T @ Ac) / n
    off = G - np.diag(np.diag(G))
    val = float((off * off).sum())
    g = (4.0 / n) * (Ac @ off)
    g = g - g.mean(axis=0, keepdims=True)      # centring correction
    return val, g


def check(n=9, K=5, eps=1e-6, seed=0):
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((n, K)).astype(np.float64)
    val, g = penalty_and_grad(A)
    num = np.zeros_like(A)
    for i in range(n):
        for k in range(K):
            old = A[i, k]
            A[i, k] = old + eps; vp = penalty(A)
            A[i, k] = old - eps; vm = penalty(A)
            A[i, k] = old
            num[i, k] = (vp - vm) / (2 * eps)
    abs_err = float(np.abs(num - g).max())
    denom = np.maximum(np.abs(num) + np.abs(g), 1e-12)
    rel_err = float((np.abs(num - g) / denom).max())
    print("scalar value        : %.10f" % val)
    print("max ABS error       : %.3e" % abs_err)
    print("max REL error       : %.3e" % rel_err)
    scale = float(np.abs(num).max())
    tol = 1e-6 * max(1.0, scale)
    ok = abs_err < tol
    print("tolerance (1e-6 x scale %.3f) = %.3e -> %s" % (scale, tol, "PASS" if ok else "FAIL"))
    # a second case with correlated columns, which is what the penalty is for
    B = rng.standard_normal((n, 2)).astype(np.float64)
    A2 = np.concatenate([B, B + 0.05 * rng.standard_normal((n, 2)), rng.standard_normal((n, K - 4))], axis=1)
    v2, g2 = penalty_and_grad(A2)
    num2 = np.zeros_like(A2)
    for i in range(n):
        for k in range(A2.shape[1]):
            old = A2[i, k]
            A2[i, k] = old + eps; vp = penalty(A2)
            A2[i, k] = old - eps; vm = penalty(A2)
            A2[i, k] = old
            num2[i, k] = (vp - vm) / (2 * eps)
    e2 = float(np.abs(num2 - g2).max())
    print("\ncorrelated case: penalty %.6f | max ABS error %.3e -> %s" % (v2, e2, "PASS" if e2 < 1e-6 * max(1.0, float(np.abs(num2).max())) else "FAIL"))
    return ok and e2 < 1e-6 * max(1.0, float(np.abs(num2).max()))


if __name__ == "__main__":
    import sys
    sys.exit(0 if check() else 1)
