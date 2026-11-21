import os, sys
import numpy as np
sys.path.insert(0, "/run/media/yahya/HARD DISK 4/GlassNet")
from lens.glass_lm import GlassLM

V, T, B = 7, 5, 3
lm = GlassLM(V, d=8, layers=1, n_heads=2, d_mlp=16, T=T, seed=4, emb_rank=2)
rng = np.random.default_rng(0)
toks = rng.integers(0, V, size=(B, T))
tgts = rng.integers(0, V, size=(B, T))
w = rng.random((B, T))
_, _, g = lm.loss_and_grads(toks, tgts, unk=-1, pos_weight=w)

eps, worst = 1e-6, 0.0
for name in ("A", "B", "P", "Wq_0", "lnf_scale"):
    flat = lm.p[name].reshape(-1); an = g[name].reshape(-1)
    num = np.zeros(min(flat.size, 6))
    for i in range(num.size):
        orig = flat[i]
        flat[i] = orig + eps; lp, _, _ = lm.loss_and_grads(toks, tgts, unk=-1, pos_weight=w)
        flat[i] = orig - eps; lmn, _, _ = lm.loss_and_grads(toks, tgts, unk=-1, pos_weight=w)
        flat[i] = orig
        num[i] = (lp - lmn) / (2 * eps)
    den = np.maximum(np.abs(num) + np.abs(an[:num.size]), 1e-12)
    rel = float((np.abs(num - an[:num.size]) / den).max()); worst = max(worst, rel)
    print("  %-10s worst relative %.3e  %s" % (name, rel, "ok" if rel < 1e-5 else "FAIL"))
print("WEIGHTED-LOSS GRADIENT: %s (worst %.3e)" % ("PASS" if worst < 1e-5 else "FAIL", worst))
