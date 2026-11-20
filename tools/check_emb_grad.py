"""Is the emb / concept.W gradient error MINE or PRE-EXISTING? Same check on the ordinary (non-structural) model.

If the ordinary path shows the same discrepancy, the structural change did not introduce it and the finding is a pre-existing engine
defect, which must be reported as such and NOT hidden behind the new feature.
"""
import sys, os
import numpy as np
ROOT = "/run/media/yahya/HARD DISK 4/GlassNet"
sys.path.insert(0, ROOT)
os.chdir(ROOT)
import lens, lens.tensor as T
from lens.concepts import Concept
T.set_dtype(np.float64)

rng = np.random.default_rng(0)
V, K, D, W = 40, 6, 8, 4
concepts = [Concept("c%d" % k, np.sort(rng.choice(V, size=int(rng.integers(3, 7)), replace=False)).tolist(), support=0.05) for k in range(K)]
ids = rng.integers(0, V, size=(5, W)); y = rng.integers(0, V, size=5)

for structural in (False, True):
    net = lens.Net(V, concepts, d=D, window=W, seed=0, lam_concept=0.0, lam_act=0.0,
                   structural_answer=structural, structural_rank=3, device="cpu")
    params = net.parameters()
    total, _ = net.loss(ids, y); total.backward()
    print("--- structural=%s ---" % structural)
    eps = 1e-6
    for p in params:
        nm = str(getattr(p, "name", "?"))
        if nm not in ("emb", "concept.W", "concept.b", "answer.W", "answer.b", "ans_A", "ans_B"):
            continue
        if p.grad is None:
            print("  %-10s NO GRAD" % nm); continue
        base = np.asarray(p.data, dtype=np.float64).copy()
        an = np.asarray(p.grad, dtype=np.float64).copy()
        num = np.zeros_like(base); flat = base.reshape(-1)
        for j in range(min(flat.size, 25)):
            idx = np.unravel_index(j, base.shape)
            p.data[idx] = base[idx] + eps; vp = float(net.loss(ids, y)[0].data)
            p.data[idx] = base[idx] - eps; vm = float(net.loss(ids, y)[0].data)
            p.data[idx] = base[idx]
            num[idx] = (vp - vm) / (2 * eps)
        err = float(np.abs(num.reshape(-1) - an.reshape(-1)).max())
        rel = err / max(1e-12, float(np.abs(an).max()))
        print("  %-10s max abs err %.3e   (rel to its own largest gradient %.2e)" % (nm, err, rel))
