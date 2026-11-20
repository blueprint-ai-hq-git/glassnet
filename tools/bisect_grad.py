"""Bisect the discrepancy with a CLOSED-FORM comparison instead of finite differences.

For cross-entropy, dL/db = mean_i(softmax(logits_i) - onehot(y_i)) exactly. So the engine's analytic gradient for answer.b can be
compared to a number computed in plain numpy from the same logits, with no finite differences at all. If they agree, the engine is right
and the finite-difference harness was the broken thing; if they disagree, the backward pass is wrong and the arm stays held.
"""
import sys, os
import numpy as np
ROOT = "/run/media/yahya/HARD DISK 4/GlassNet"
sys.path.insert(0, ROOT); os.chdir(ROOT)
import lens, lens.tensor as T
from lens.concepts import Concept
T.set_dtype(np.float64)
rng = np.random.default_rng(0)
V, K, D, W = 40, 6, 8, 4
concepts = [Concept("c%d" % k, np.sort(rng.choice(V, size=4, replace=False)).tolist(), support=0.05) for k in range(K)]
ids = rng.integers(0, V, size=(5, W)); y = rng.integers(0, V, size=5)

for structural in (False, True):
    net = lens.Net(V, concepts, d=D, window=W, seed=0, lam_concept=0.0, lam_act=0.0,
                   structural_answer=structural, structural_rank=3, device="cpu")
    # give the structural correction something non-zero so the path is fully exercised
    if structural:
        np.asarray(net.ans_A.data)[...] = rng.standard_normal((K, 3)) * 0.1
    total, _ = net.loss(ids, y)
    total.backward()
    lg = np.asarray(net.forward_arrays(ids)["logits"], dtype=np.float64)
    p = np.exp(lg - lg.max(axis=1, keepdims=True)); p /= p.sum(axis=1, keepdims=True)
    closed = p.copy(); closed[np.arange(len(y)), y] -= 1.0; closed = closed.mean(axis=0)
    an = np.asarray(net.answer.b.grad, dtype=np.float64)
    print("--- structural=%s" % structural)
    print("   analytic  dL/db : max %.6e  sum %.3e" % (np.abs(an).max(), an.sum()))
    print("   closed-form      : max %.6e  sum %.3e" % (np.abs(closed).max(), closed.sum()))
    print("   max abs difference: %.3e   (relative to largest: %.2e)" %
          (np.abs(an - closed).max(), np.abs(an - closed).max() / max(1e-12, np.abs(closed).max())))
    # and the same closed form for the concept activations' bias, as a second, independent parameter
    if net.concept.b.grad is not None:
        print("   concept.b grad present, max %.3e" % np.abs(np.asarray(net.concept.b.grad)).max())
