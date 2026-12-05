ROOT = os.path.dirname(os.path.abspath(__file__))  # resolved from this file; no machine path
import os
"""The end-to-end check that was skipped: does the cell's certified backward compose with the readout and the loss?

The cell's own gradient check only ever exercised the case where the loss touches the cell state DIRECTLY. In the real harness the loss reaches the state through a readout matmul
(`logits = cs @ Wc + bc`) and a softmax cross entropy. That composition has never been verified, and the harness that skipped it produced a model that did not learn.

Whole-stack finite-difference test on small dimensions: every cell parameter, plus Wc and bc, checked against central differences of the ACTUAL loss the trainer minimises.
"""
import sys, numpy as np
sys.path.insert(0, ROOT)
from lens import cell as C

d, H, V, T = 5, 4, 7, 6
rng = np.random.default_rng(0)
p = C.init(d, H, seed=0)
Wc = rng.standard_normal((H, V)) * 0.3
bc = rng.standard_normal(V) * 0.1
xs = rng.standard_normal((T, d)) * 0.6
y = rng.integers(0, V, size=T)
UNK = 0

def loss_and_grads():
    cs, cache = C.forward(p, xs, H)
    lg = cs @ Wc + bc
    lg = lg.copy(); lg[:, UNK] = -1e9
    m = lg.max(axis=1, keepdims=True); e = np.exp(lg - m); pr = e / e.sum(axis=1, keepdims=True)
    w = (y != UNK).astype(np.float64); w = w / max(w.sum(), 1.0)
    L = float(-(w * np.log(pr[np.arange(T), y] + 1e-12)).sum())
    dl = pr.copy(); dl[np.arange(T), y] -= 1.0; dl *= w[:, None]
    gWc = cs.T @ dl; gbc = dl.sum(0)
    dcs = dl @ Wc.T
    gp = C.backward(p, cache, dcs)
    return L, gp, gWc, gbc

L0, gp, gWc, gbc = loss_and_grads()

def num_grad(obj, key=None, idx=None):
    eps = 1e-6
    if idx is None:
        arr = obj[key]
        out = np.zeros_like(arr)
        it = np.nditer(arr, flags=["multi_index"])
        for _ in it:
            i = it.multi_index
            old = arr[i]
            arr[i] = old + eps; Lp, _, _, _ = loss_and_grads()
            arr[i] = old - eps; Lm, _, _, _ = loss_and_grads()
            arr[i] = old
            out[i] = (Lp - Lm) / (2 * eps)
        return out
    old = obj[idx]
    obj[idx] = old + eps; Lp = loss_and_grads()[0]
    obj[idx] = old - eps; Lm = loss_and_grads()[0]
    obj[idx] = old
    return (Lp - Lm) / (2 * eps)

allpass = True
print("%-6s %12s %-12s %s" % ("param", "worst err", "where", "verdict"))
for k in sorted(p):
    n = num_grad(p, key=k)
    a = gp[k]
    denom = max(1e-8, float(np.abs(n).max()))
    err = float(np.abs(n - a).max()) / denom
    allpass &= err < 1e-5
    print("%-6s %12.3e %-12s %s" % (k, err, "", "PASS" if err < 1e-5 else "FAIL"))

# my first version passed a dict wrapper to num_grad and hit KeyError; Wc and bc are module-level arrays, so index them directly
n = np.zeros_like(Wc)
for i in range(H):
    for j in range(V):
        old = Wc[i, j]
        Wc[i, j] = old + 1e-6; Lp = loss_and_grads()[0]
        Wc[i, j] = old - 1e-6; Lm = loss_and_grads()[0]
        Wc[i, j] = old
        n[i, j] = (Lp - Lm) / 2e-6
err = float(np.abs(n - gWc).max()) / max(1e-8, float(np.abs(n).max()))
allpass &= err < 1e-5
print("%-6s %12.3e %-12s %s" % ("Wc", err, "", "PASS" if err < 1e-5 else "FAIL"))

n = np.zeros_like(bc)
for j in range(V):
    old = bc[j]
    bc[j] = old + 1e-6; Lp = loss_and_grads()[0]
    bc[j] = old - 1e-6; Lm = loss_and_grads()[0]
    bc[j] = old
    n[j] = (Lp - Lm) / 2e-6
err = float(np.abs(n - gbc).max()) / max(1e-8, float(np.abs(n).max()))
allpass &= err < 1e-5
print("%-6s %12.3e %-12s %s" % ("bc", err, "", "PASS" if err < 1e-5 else "FAIL"))
print()
print("loss at the check point: %.6f" % L0)
print("VERDICT: %s" % ("COMPOSITION CERTIFIED - cell + readout + loss agree with finite differences" if allpass else "COMPOSITION FAILS - do not train"))
