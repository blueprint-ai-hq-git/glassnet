ROOT = os.path.dirname(os.path.abspath(__file__))  # resolved from this file; no machine path
import os
"""Certify the gated cell: gradients against finite differences, and does it actually hold memory to 16 steps?

Two questions, both required before the arm can be built:
  1. GRADIENTS - every parameter of lens/cell.py checked against central finite differences, in float64.
  2. MEMORY - the falsifier's precondition. Perturb the input at t-16 and measure how far the cell state moves at t. The skip probe
     (docs/history/SKIP-FEASIBILITY.md) never got above 1.719% with a tanh carry; the gate is 10%. If this structure cannot reach it on random
     weights, no arm should be built on it.
"""
import sys, numpy as np
sys.path.insert(0, ROOT)
from lens import cell as C

d, H = 8, 16
rng = np.random.default_rng(0)
P = C.init(d, H, seed=0)
T = 32
xs = rng.standard_normal((T, d)) * 0.5

def loss_of(Pp):
    cs, cache = C.forward(Pp, xs, H)
    w = np.linspace(0.5, 1.5, T)[:, None]          # nontrivial upstream weights so no term is silently zero
    return float((cs * w).sum()), cs, cache

print("1. GRADIENT CHECK (central finite differences, float64)")
L, cs, cache = loss_of(P)
dc_direct = np.linspace(0.5, 1.5, T)[:, None] * np.ones((1, H))   # matches the loss weights exactly
g = C.backward(P, cache, dc_direct)
eps = 1e-6
worst = 0.0
for k in sorted(P):
    arr = P[k]
    num = np.zeros_like(arr)
    it = np.nditer(arr, flags=["multi_index"])
    for _ in it:
        i = it.multi_index
        old = arr[i]
        arr[i] = old + eps; fp = loss_of(P)[0]
        arr[i] = old - eps; fm = loss_of(P)[0]
        arr[i] = old
        num[i] = (fp - fm) / (2 * eps)
    denom = max(1.0, float(np.abs(num).max()))
    err = float(np.abs(num - g[k]).max()) / denom
    worst = max(worst, err)
    print("   %-4s max rel err %.3e  %s" % (k, err, "PASS" if err < 1e-5 else "FAIL"))
print("   worst %.3e -> %s" % (worst, "ALL PASS" if worst < 1e-5 else "FAILED"))

print()
print("2. MEMORY PROBE - perturb input at t-k, measure relative cell-state shift at t")
for beta_label, Ptest in (("random init", P),):
    base = rng.standard_normal((T, d)) * 0.5
    cs0, _ = C.forward(Ptest, base, H)
    print("   %-14s %8s %10s" % ("variant", "k", "shift"))
    for k in (1, 4, 8, 16, 24):
        tot = 0.0; reps = 6
        for r_i in range(reps):
            pert = base.copy()
            pert[T - 1 - k] = pert[T - 1 - k] + rng.standard_normal(d) * 1.0
            cs1, _ = C.forward(Ptest, pert, H)
            tot += float(np.linalg.norm(cs1[-1] - cs0[-1]) / (np.linalg.norm(cs0[-1]) + 1e-12))
        print("   %-14s %8d %9.2f%%" % (beta_label, k, 100 * tot / reps))
print()
print("gate for the arm: k=16 shift above 10% (the tanh carry reached only 1.719%)")
