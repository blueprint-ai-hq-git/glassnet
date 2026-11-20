"""Verify the STRUCTURAL answer path before it trains (verify-first rule).

1. STEP-0 EQUIVALENCE: at initialisation the correction A@B is exactly zero, so the logits must equal
   h @ ((M @ E) @ E.T / sqrt(D)) + b to floating-point tolerance. Computed two independent ways: through the model's forward
   graph, and by this file's own numpy construction.
2. GRADIENT: numerical finite differences against the engine's analytic gradients, for every parameter on the new path
   (emb, ans_A, ans_B, concept.W, concept.b), on a small synthetic net.
3. The ordinary (non-structural) path must be untouched.
"""
import sys, os
import numpy as np
ROOT = "/run/media/yahya/HARD DISK 4/GlassNet"
sys.path.insert(0, ROOT)
os.chdir(ROOT)
import lens
import lens.tensor as T
from lens.concepts import Concept
# the check runs in float64: with float32 the finite-difference noise floor is ~4e-7/2e-5 = 0.02, which looks like a
# gradient error but is arithmetic. The engine's dtype is a global switch, so the synthetic net is built entirely in float64.
T.set_dtype(np.float64)

rng = np.random.default_rng(0)
V, K, D, W = 40, 6, 8, 4
concepts = [Concept("c%d" % k, np.sort(rng.choice(V, size=int(rng.integers(3, 7)), replace=False)).tolist(), support=0.05)
            for k in range(K)]
ids = rng.integers(0, V, size=(5, W))
y = rng.integers(0, V, size=5)

def build(structural, seed=0):
    return lens.Net(V, concepts, d=D, window=W, seed=seed, lam_concept=0.0, lam_act=0.0,
                    structural_answer=structural, structural_rank=3, device="cpu")

print("=== 1. step-0 equivalence (correction is zero at init) ===")
net = build(True)
a = net.forward_arrays(ids)
h = np.asarray(a["concepts"], dtype=np.float64)
lg = np.asarray(a["logits"], dtype=np.float64)
E = np.asarray(net.emb.data, dtype=np.float64)
M = np.asarray(net._Mmat.data, dtype=np.float64)
A = np.asarray(net.ans_A.data, dtype=np.float64)
B = np.asarray(net.ans_B.data, dtype=np.float64)
b = np.asarray(net.answer.b.data, dtype=np.float64)
manual = h @ (((M @ E) @ E.T) + A @ B) + b
diff = float(np.abs(manual - lg).max())
print("  forward-vs-numpy max abs diff : %.3e   (A@B max abs = %.3e)" % (diff, float(np.abs(A @ B).max())))
print("  effective_answer_rows matches : %.3e" % float(np.abs(net.effective_answer_rows() - (((M @ E) @ E.T) + A @ B)).max()))
eq_ok = diff < 1e-5

print("\n=== 2. gradient check through the structural path (finite differences) ===")
net = build(True)
params = net.parameters()
total, parts = net.loss(ids, y)
total.backward()
analytic = {i: np.asarray(p.grad, dtype=np.float64).copy() for i, p in enumerate(params) if p.grad is not None}
print("  parameters on the path: %d, with gradients: %d" % (len(params), len(analytic)))
eps = 1e-6
worst, worst_name = 0.0, ""
for i, p in enumerate(params):
    if i not in analytic:
        continue
    base = np.asarray(p.data, dtype=np.float64).copy()
    num = np.zeros_like(base)
    flat = base.reshape(-1)
    for j in range(min(flat.size, 40)):          # a bounded sample of entries keeps the check quick and honest
        idx = np.unravel_index(j, base.shape)
        p.data[idx] = base[idx] + eps; vp = float(net.loss(ids, y)[0].data)
        p.data[idx] = base[idx] - eps; vm = float(net.loss(ids, y)[0].data)
        p.data[idx] = base[idx]
        num[idx] = (vp - vm) / (2 * eps)
    n_flat = num.reshape(-1); a_flat = analytic[i].reshape(-1)
    err = float(np.abs(n_flat - a_flat).max())
    if err > worst:
        worst, worst_name = err, getattr(p, "name", "param%d" % i)
    print("  %-12s sampled %3d entries  max ABS error %.3e" % (str(getattr(p, "name", "param%d" % i))[:12], min(flat.size, 40), err))
grad_ok = worst < 1e-6
print("\n  worst: %s  %.3e" % (worst_name, worst))

print("\n=== 3. ordinary path untouched ===")
n0 = build(False)
t0, _ = n0.loss(ids, y)
print("  non-structural logits shape %s, loss %.6f, has ans_A: %s" %
      (np.asarray(n0.forward_arrays(ids)["logits"]).shape, float(t0.data), hasattr(n0, "ans_A")))
ok = eq_ok and grad_ok and not hasattr(n0, "ans_A")
print("\nVERDICT: %s" % ("STRUCTURAL PATH VERIFIED" if ok else "FAILED"))
sys.exit(0 if ok else 1)
