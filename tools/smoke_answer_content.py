"""Prove the output-side term is wired: present at lam>0, absent and byte-identical at lam=0, and it touches ONLY the answer matrix.

Synthetic vocab and concepts, no corpus needed, CPU. This is the "silent no-op" gate: a flag that does nothing must be visible here.
"""
import sys, os
import numpy as np
ROOT = "/run/media/yahya/HARD DISK 4/GlassNet"
sys.path.insert(0, ROOT)
os.chdir(ROOT)
import lens
from lens.concepts import Concept

rng = np.random.default_rng(0)
V = 40
vocab = ["w%d" % i for i in range(V)]
concepts = [Concept("c%d" % k, np.sort(rng.choice(V, size=4, replace=False)).tolist(), support=0.05) for k in range(5)]
ids = rng.integers(0, V, size=(8, 4))

def build(lam):
    net = lens.Net(V, concepts, d=8, window=4, seed=0, lam_concept=0.0, lam_act=0.0,
                   lam_answer_content=lam, device="cpu")
    return net

out = {}
for lam in (0.0, 0.5):
    net = build(lam)
    y = rng.integers(0, V, size=8)
    total, parts = net.loss(ids, y)
    total.backward()
    grads = {"answer": np.array(net.answer.W.grad, copy=True) if net.answer.W.grad is not None else None,
             "emb": np.array(net.emb.W.grad, copy=True) if getattr(net.emb, "W", None) is not None and net.emb.W.grad is not None else None}
    out[lam] = {"total": float(total.data), "parts": dict(parts), "grads": grads}

a, b = out[0.0], out[0.5]
print("lam=0.0  total %.8f  parts %s" % (a["total"], sorted(a["parts"])))
print("lam=0.5  total %.8f  parts %s" % (b["total"], sorted(b["parts"])))
print()
print("term present only at lam>0      : %s" % ("PASS" if ("answer_content" in b["parts"] and "answer_content" not in a["parts"]) else "FAIL"))
print("  value at lam=0.5              : %.6f" % b["parts"].get("answer_content", float("nan")))
print("total loss changed              : %s (diff %.6f)" % ("PASS" if abs(a["total"] - b["total"]) > 1e-9 else "FAIL", b["total"] - a["total"]))
diff_answer = float(np.abs(a["grads"]["answer"] - b["grads"]["answer"]).max())
same_emb = (a["grads"]["emb"] is None and b["grads"]["emb"] is None) or (
    a["grads"]["emb"] is not None and b["grads"]["emb"] is not None
    and np.abs(a["grads"]["emb"] - b["grads"]["emb"]).max() == 0.0)
print("answer-matrix gradient changed  : %s (max diff %.6e)" % ("PASS" if diff_answer > 0 else "FAIL", diff_answer))
print("embedding gradient untouched    : %s" % ("PASS" if same_emb else "FAIL (the term must not touch anything but the answer matrix)"))
ok = ("answer_content" in b["parts"] and "answer_content" not in a["parts"] and abs(a["total"] - b["total"]) > 1e-9
      and diff_answer > 0 and same_emb)
print("\nVERDICT: %s" % ("TERM IS WIRED AND LOCAL" if ok else "FAILED"))
sys.exit(0 if ok else 1)
