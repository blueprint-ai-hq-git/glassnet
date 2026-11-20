"""Is net.loss() deterministic? If not, every finite-difference check on it is invalid and the "gradient error" is a harness fact."""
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
net = lens.Net(V, concepts, d=D, window=W, seed=0, lam_concept=0.0, lam_act=0.0, device="cpu")

vals = []
for _ in range(4):
    v = float(net.loss(ids, y)[0].data)
    vals.append(v)
print("loss called 4x on identical inputs: %s" % ["%.12f" % v for v in vals])
print("deterministic: %s" % (len(set("%.12f" % v for v in vals)) == 1))

# same, but through the raw forward + a CE computed here in float64
def loss_direct():
    a = net.forward_arrays(ids)
    lg = np.asarray(a["logits"], dtype=np.float64)
    m = lg.max(axis=1, keepdims=True)
    lp = lg - m - np.log(np.exp(lg - m).sum(axis=1, keepdims=True))
    return float(-lp[np.arange(len(y)), y].mean())

d2 = [loss_direct() for _ in range(4)]
print("forward_arrays 4x: %s" % ["%.12f" % v for v in d2])
print("deterministic: %s" % (len(set("%.12f" % v for v in d2)) == 1))
print("net.loss vs own CE: %.12f vs %.12f (diff %.3e)" % (vals[0], d2[0], abs(vals[0] - d2[0])))

# and does the analytic gradient match a finite difference of the DIRECT loss?
p = net.answer.b
net.loss(ids, y)[0].backward()
an = np.asarray(p.grad, dtype=np.float64).copy()
base = np.asarray(p.data, dtype=np.float64).copy()
eps = 1e-7
num = np.zeros_like(base)
def loss_direct_p():
    a = net.forward_arrays(ids)
    lg = np.asarray(a["logits"], dtype=np.float64)
    m = lg.max(axis=1, keepdims=True)
    lp = lg - m - np.log(np.exp(lg - m).sum(axis=1, keepdims=True))
    return float(-lp[np.arange(len(y)), y].mean())
for j in range(len(base)):
    p.data[j] = base[j] + eps; vp = loss_direct_p()
    p.data[j] = base[j] - eps; vm = loss_direct_p()
    p.data[j] = base[j]
    num[j] = (vp - vm) / (2 * eps)
print("\nanswer.b: max abs err vs DIRECT loss finite differences = %.3e (largest grad %.3e)" %
      (float(np.abs(num - an).max()), float(np.abs(an).max())))
