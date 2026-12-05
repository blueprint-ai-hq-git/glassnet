ROOT = os.path.dirname(os.path.abspath(__file__))  # resolved from this file; no machine path
import os
"""Numerical check of the new RL op before any training run uses it."""
import sys, numpy as np
sys.path.insert(0, ROOT)
from glassnet.tensor import Tensor
from glassnet.rl import logp_selected

def check(weights):
    rng = np.random.default_rng(0)
    L = rng.normal(0, 1.2, size=(6, 13))
    lab = np.array([2, 5, 11, 0, 7, 3])
    T = Tensor(L.copy(), requires_grad=True)
    loss = logp_selected(T, lab, weights)
    loss.backward()
    ana = np.asarray(T.grad, dtype=np.float64)
    num = np.zeros_like(L); eps = 1e-5
    for idx in np.ndindex(L.shape):
        A = L.copy(); A[idx] += eps
        Bv = L.copy(); Bv[idx] -= eps
        num[idx] = (float(logp_selected(Tensor(A), lab, weights).data)
                    - float(logp_selected(Tensor(Bv), lab, weights).data)) / (2*eps)
    rel = np.abs(ana-num) / (np.abs(num) + 1e-8)
    tag = "weights" if weights is not None else "unweighted"
    print("%-11s max abs %.3e  max rel %.3e  %s" % (tag, np.abs(ana-num).max(), rel.max(),
          "PASS" if rel.max() < 1e-5 else "FAIL"))

check(None)
check(np.array([1.0, -0.5, 0.25, 1.5, -1.0, 0.0]))
