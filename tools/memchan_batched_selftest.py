"""Certify the BATCHED memory channel: exact no-op, then every gradient against finite differences."""
import sys, numpy as np
sys.path.insert(0, "/run/media/yahya/HARD DISK 4/GlassNet/lens")
from memchan import init_params_batched, forward_batched, backward_batched

H, K, B = 6, 4, 3
rng = np.random.default_rng(11)
P = init_params_batched(H, K, B, seed=2)
h = rng.standard_normal((B, H))
M = rng.standard_normal((B, K, H))
d_out = rng.standard_normal((B, H))
d_M_out = rng.standard_normal((B, K, H))

out0, M0, _ = forward_batched(P, h, M)
print("1) no-op at init: max |out - h| = %.3e  (must be exactly 0)" % np.max(np.abs(out0 - h)))

Prand = {kk: rng.standard_normal(P[kk].shape) * 0.3 for kk in ("Wq", "Wk", "Wo")}
Prand["decay"] = np.array([0.82, 0.71, 0.93, 0.66])
Prand["M0"] = np.zeros((B, K, H))

def L(params):
    o, Mn, _ = forward_batched(params, h, M)
    return float((o * d_out).sum() + (Mn * d_M_out).sum())

_, _, cache = forward_batched(Prand, h, M)
G, dh, dM = backward_batched(Prand, cache, d_out, d_M_out)

def numeric(arr, eps=1e-6):
    g = np.zeros_like(arr)
    it = np.nditer(arr, flags=["multi_index"])
    for _ in it:
        i = it.multi_index
        orig = arr[i]
        arr[i] = orig + eps; lp = L(Prand)
        arr[i] = orig - eps; lm = L(Prand)
        arr[i] = orig
        g[i] = (lp - lm) / (2 * eps)
    return g

worst = 0.0
print("\n2) gradient check, central differences, eps 1e-6")
print("   %-8s %-13s %-13s %s" % ("param", "max abs diff", "max rel diff", "result"))
for kk in ("Wq", "Wk", "Wo", "decay"):
    num = numeric(Prand[kk]); ana = G[kk]
    rel = np.max(np.abs(ana - num) / (np.abs(ana) + np.abs(num) + 1e-12))
    worst = max(worst, rel)
    print("   %-8s %-13.3e %-13.3e %s" % (kk, np.max(np.abs(ana - num)), rel, "PASS" if rel < 1e-5 else "FAIL"))
for nm, ana, arr in (("dh", dh, h), ("dM", dM, M)):
    num = numeric(arr)
    rel = np.max(np.abs(ana - num) / (np.abs(ana) + np.abs(num) + 1e-12))
    worst = max(worst, rel)
    print("   %-8s %-13.3e %-13.3e %s" % (nm, np.max(np.abs(ana - num)), rel, "PASS" if rel < 1e-5 else "FAIL"))

outP, _, _ = forward_batched(Prand, h, M)
print("\n3) with Wo non-zero: max |out - h| = %.4f  (must be well above 0)" % np.max(np.abs(outP - h)))
_, Mn, _ = forward_batched(Prand, h, M)
print("4) bank moves: max |M_next - M| = %.4f" % np.max(np.abs(Mn - M)))
print("5) banks are INDEPENDENT per sample: %s" % ("yes" if not np.allclose(Mn[0], Mn[1]) else "NO - shared across the batch, that is a bug"))
print("\nWORST RELATIVE GRADIENT ERROR: %.3e" % worst)
print("MEMCHAN BATCHED SELF-TEST: %s" % ("PASS" if worst < 1e-5 else "FAIL"))
