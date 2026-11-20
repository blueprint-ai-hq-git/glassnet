"""CLEAN gradient check of the structural answer path: float64 asserted, finite differences from the model's own forward.

The earlier attempt perturbed parameter storage that was float32 while differencing a float64 loss, which manufactures a ~1e-2 error
that looks like a gradient bug. This one asserts the dtype before measuring, computes the loss from net.forward_arrays + an explicit
cross-entropy, and compares against the engine's analytic gradients.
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
net = lens.Net(V, concepts, d=D, window=W, seed=0, lam_concept=0.0, lam_act=0.0,
               structural_answer=True, structural_rank=3, device="cpu")
print("parameter dtype: %s (must be float64)" % net.emb.data.dtype)
assert np.asarray(net.emb.data).dtype == np.float64

def loss_direct():
    a = net.forward_arrays(ids)
    lg = np.asarray(a["logits"], dtype=np.float64)
    m = lg.max(axis=1, keepdims=True)
    lp = lg - m - np.log(np.exp(lg - m).sum(axis=1, keepdims=True))
    return float(-lp[np.arange(len(y)), y].mean())

total, _ = net.loss(ids, y); total.backward()
print("net.loss %.12f vs direct %.12f (diff %.2e)" % (float(total.data), loss_direct(), abs(float(total.data) - loss_direct())))
eps = 1e-7
worst = 0.0
for p in net.parameters():
    nm = str(getattr(p, "name", "?"))
    an = np.asarray(p.grad, dtype=np.float64).copy()
    base = np.asarray(p.data, dtype=np.float64).copy()
    num = np.zeros_like(base); flat = base.reshape(-1)
    for j in range(min(flat.size, 30)):
        idx = np.unravel_index(j, base.shape)
        p.data[idx] = base[idx] + eps; vp = loss_direct()
        p.data[idx] = base[idx] - eps; vm = loss_direct()
        p.data[idx] = base[idx]
        num[idx] = (vp - vm) / (2 * eps)
    err = float(np.abs(num.reshape(-1) - an.reshape(-1)).max())
    rel = err / max(1e-12, float(np.abs(an).max()))
    worst = max(worst, err)
    print("  %-10s sampled %3d  max abs err %.3e  rel %.2e" % (nm[:10], min(flat.size, 30), err, rel))
ok = worst < 1e-6
print("\nVERDICT: %s (worst %.2e)" % ("STRUCTURAL PATH GRADIENTS CORRECT" if ok else "FAILED", worst))
sys.exit(0 if ok else 1)
