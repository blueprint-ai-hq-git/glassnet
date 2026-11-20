"""CERTIFY the structural answer path in closed form - no finite differences, so no caching artefact.

For logits = H @ rows + b with cross-entropy:
    dL/db    = mean_i(softmax_i - onehot_i)
    dL/drows = H^T @ (softmax - onehot) / N
    rows     = (M @ E) @ E^T + A @ B
    dL/dA    = dL/drows @ B^T
    dL/dB    = A^T @ dL/drows
Each of these is computed here in plain numpy from the model's own forward output and compared with the engine's analytic gradient.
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
# make the correction non-zero so A@B is fully exercised (A starts at zero by design)
np.asarray(net.ans_A.data)[...] = rng.standard_normal((K, 3)) * 0.3
total, _ = net.loss(ids, y); total.backward()

H = np.asarray(net.forward_arrays(ids)["concepts"], dtype=np.float64)
lg = np.asarray(net.forward_arrays(ids)["logits"], dtype=np.float64)
Pp = np.exp(lg - lg.max(axis=1, keepdims=True)); Pp /= Pp.sum(axis=1, keepdims=True)
G = Pp.copy(); G[np.arange(len(y)), y] -= 1.0
N = len(y)
A = np.asarray(net.ans_A.data, dtype=np.float64); B = np.asarray(net.ans_B.data, dtype=np.float64)
d_rows = (H.T @ G) / N
exp = {"answer.b": G.mean(axis=0), "ans_A": d_rows @ B.T, "ans_B": A.T @ d_rows}
got = {"answer.b": np.asarray(net.answer.b.grad, dtype=np.float64),
       "ans_A": np.asarray(net.ans_A.grad, dtype=np.float64),
       "ans_B": np.asarray(net.ans_B.grad, dtype=np.float64)}
print("closed-form certification of the structural answer path (A is non-zero here to exercise A@B):")
worst = 0.0
for k in exp:
    err = float(np.abs(got[k] - exp[k]).max())
    scale = max(1e-12, float(np.abs(exp[k]).max()))
    worst = max(worst, err / scale)
    print("  %-9s max abs err %.3e   relative %.2e" % (k, err, err / scale))
ok = worst < 1e-9
print("\nVERDICT: %s (worst relative %.2e)" % ("STRUCTURAL GRADIENTS CERTIFIED" if ok else "FAILED", worst))
sys.exit(0 if ok else 1)
