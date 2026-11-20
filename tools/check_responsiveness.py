"""Does the loss RESPOND to each parameter at all? A big perturbation must move the loss; if it does not, the graph is not reading it."""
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
    def L():
        a = net.forward_arrays(ids)
        lg = np.asarray(a["logits"], dtype=np.float64)
        m = lg.max(axis=1, keepdims=True)
        lp = lg - m - np.log(np.exp(lg - m).sum(axis=1, keepdims=True))
        return float(-lp[np.arange(len(y)), y].mean())
    base = L()
    print("--- structural=%s   base loss %.6f" % (structural, base))
    for nm in ("answer.b", "ans_A", "ans_B", "emb", "concept.W"):
        p = getattr(net, "ans_A", None) if nm == "ans_A" else None
        if nm == "ans_A": p = net.ans_A
        elif nm == "ans_B": p = net.ans_B
        elif nm == "answer.b": p = net.answer.b
        elif nm == "emb": p = net.emb
        elif nm == "concept.W": p = net.concept.W
        old = np.asarray(p.data, dtype=np.float64).copy()
        arr = np.asarray(p.data)
        arr[0, ...] if arr.ndim > 1 else None
        arr += 1.0                      # +1 on EVERY entry: impossible to miss if the graph reads it
        after = L()
        arr[...] = old
        print("   %-10s loss %.6f -> %.6f   moved by %+.6f" % (nm, base, after, after - base))
