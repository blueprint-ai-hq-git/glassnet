ROOT = os.path.dirname(os.path.abspath(__file__))  # resolved from this file; no machine path
import os
"""Self-test for lens.memchan: prove the no-op, then certify every gradient against finite differences."""
import sys, numpy as np
sys.path.insert(0, ROOT)
sys.path.insert(0, "ROOT/lens")
from memchan import init_params, forward, backward

H, K, B = 8, 4, 3
rng = np.random.default_rng(7)
P = init_params(H, K, seed=1)
h = rng.standard_normal((B, H))
M = rng.standard_normal((K, H))
d_out = rng.standard_normal((B, H))
d_M_out = rng.standard_normal((K, H))

# 1) THE NO-OP: with Wo = 0 the channel must not change a single number
out0, M0, c0 = forward(P, h, M)
print("1) no-op at init: max |out - h| = %.3e   (must be exactly 0)" % np.max(np.abs(out0 - h)))

# 2) gradient check on a scalar loss built from BOTH outputs, so every path is exercised
def L(params, h_, M_, d_out_, d_M_out_):
    o, Mn, _ = forward(params, h_, M_)
    return float((o * d_out_).sum() + (Mn * d_M_out_).sum())

Prand = {kk: (rng.standard_normal(P[kk].shape) * 0.3 if kk != "decay" else np.array([0.82, 0.71, 0.93, 0.66])) for kk in P}
Prand["Wo"] = rng.standard_normal((H, H)) * 0.3          # non-zero so the read path has a gradient
o, Mn, cache = forward(Prand, h, M)
# analytic gradients of the same scalar L that the finite differences will perturb
G, dh, dM = backward(Prand, cache, d_out, d_M_out)

def numeric(f, arr, eps=1e-6):
    g = np.zeros_like(arr)
    it = np.nditer(arr, flags=["multi_index"])
    for _ in it:
        i = it.multi_index
        orig = arr[i]
        arr[i] = orig + eps; lp = f()
        arr[i] = orig - eps; lm = f()
        arr[i] = orig
        g[i] = (lp - lm) / (2 * eps)
    return g

worst = 0.0
print("\n2) gradient check, central differences, eps 1e-6")
print("   %-8s %-12s %-12s %s" % ("param", "max abs diff", "max rel diff", "result"))
for kk in ("Wq", "Wk", "Wo", "decay"):
    num = numeric(lambda: L(Prand, h, M, d_out, d_M_out), Prand[kk])
    ana = G[kk]
    ad = np.max(np.abs(ana - num))
    rel = np.max(np.abs(ana - num) / (np.abs(ana) + np.abs(num) + 1e-12))
    worst = max(worst, rel)
    print("   %-8s %-12.3e %-12.3e %s" % (kk, ad, rel, "PASS" if rel < 1e-5 else "FAIL"))
num = numeric(lambda: L(Prand, h, M, d_out, d_M_out), h)
rel = np.max(np.abs(dh - num) / (np.abs(dh) + np.abs(num) + 1e-12))
worst = max(worst, rel)
print("   %-8s %-12.3e %-12.3e %s" % ("dh", np.max(np.abs(dh - num)), rel, "PASS" if rel < 1e-5 else "FAIL"))
num = numeric(lambda: L(Prand, h, M, d_out, d_M_out), M)
rel = np.max(np.abs(dM - num) / (np.abs(dM) + np.abs(num) + 1e-12))
worst = max(worst, rel)
print("   %-8s %-12.3e %-12.3e %s" % ("dM", np.max(np.abs(dM - num)), rel, "PASS" if rel < 1e-5 else "FAIL"))

# 3) the channel can actually act once Wo is non-zero
outP, _, _ = forward(Prand, h, M)
print("\n3) with Wo non-zero: max |out - h| = %.4f  (must be well above 0)" % np.max(np.abs(outP - h)))

# 4) does the bank do anything at all? write, then check it moved
_, Mn, _ = forward(Prand, h, M)
print("4) memory bank moves per step: max |M_next - M| = %.4f" % np.max(np.abs(Mn - M)))

print("\nWORST RELATIVE GRADIENT ERROR: %.3e" % worst)
print("MEMCHAN SELF-TEST: %s" % ("PASS" if worst < 1e-5 else "FAIL"))
