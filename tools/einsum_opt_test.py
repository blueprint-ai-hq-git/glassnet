"""The gap between my benchmark (0.11 s) and the live step (6.86 s per einsum) has to be explained before anything is changed.

Same shapes, same dtype, three forms:
  default np.einsum          - what the live file calls (no optimize argument)
  np.einsum(optimize=True)   - lets numpy pick a BLAS contraction path
  explicit matmul            - what I predicted would be faster
"""
import time, numpy as np
V, D, H, K, B = 12002, 128, 256, 64, 32
rng = np.random.default_rng(0)
A = rng.standard_normal((B, K, V)) * 0.01
Bm = rng.standard_normal((B, K, D)) * 0.01
emb = rng.standard_normal((V, D)) * 0.01
Wa = rng.standard_normal((H, V)) * 0.01

def t(fn, reps=3):
    fn()
    best = 1e9
    for _ in range(reps):
        t0 = time.perf_counter(); fn(); best = min(best, time.perf_counter() - t0)
    return best

forms = {
    "bkv,bkd->vd": (lambda: np.einsum("bkv,bkd->vd", A, Bm),
                    lambda: np.einsum("bkv,bkd->vd", A, Bm, optimize=True),
                    lambda: A.reshape(B*K, V).T @ Bm.reshape(B*K, D)),
    "bkv,vd->bkd": (lambda: np.einsum("bkv,vd->bkd", A, emb),
                    lambda: np.einsum("bkv,vd->bkd", A, emb, optimize=True),
                    lambda: (A.reshape(B*K, V) @ emb).reshape(B, K, D)),
    "bkv,hv->bkh": (lambda: np.einsum("bkv,hv->bkh", A, Wa),
                    lambda: np.einsum("bkv,hv->bkh", A, Wa, optimize=True),
                    lambda: (A.reshape(B*K, V) @ Wa.T).reshape(B, K, H)),
}
tot = [0.0, 0.0, 0.0]
print("%-14s %12s %12s %12s" % ("contraction", "default", "optimize", "matmul"))
for name, (f0, f1, f2) in forms.items():
    a, b, c = t(f0), t(f1), t(f2)
    tot[0] += a; tot[1] += b; tot[2] += c
    print("%-14s %11.4fs %11.4fs %11.4fs" % (name, a, b, c))
print("%-14s %11.4fs %11.4fs %11.4fs" % ("TOTAL", tot[0], tot[1], tot[2]))
print()
print("default -> optimize=True : %.1fx faster" % (tot[0] / tot[1]))
print("default -> matmul        : %.1fx faster" % (tot[0] / tot[2]))
print("optimize -> matmul       : %.2fx  (i.e. %s)" % (tot[1] / tot[2], "the same thing" if 0.85 < tot[1]/tot[2] < 1.18 else "different"))
