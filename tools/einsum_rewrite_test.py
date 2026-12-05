"""Do the three vocab-sized einsums equal plain BLAS matmuls, and how much faster are they?

Prediction on record (docs/history/STEP-PROFILE.md): rewriting these three as folded matmuls, plus float32, moves a step by at least 4x.
Falsifier on record: if the rewritten form is not at least 3x faster, the einsum form was not the cost and that explanation is wrong.

This script answers the equivalence question FIRST, because a faster wrong answer is worthless. Same inputs, both forms, elementwise difference.
"""
import time, numpy as np
V, D, H, K, B = 12002, 128, 256, 64, 32
rng = np.random.default_rng(0)

def t(fn, reps=3):
    fn()
    best = 1e9
    for _ in range(reps):
        t0 = time.perf_counter(); fn(); best = min(best, time.perf_counter() - t0)
    return best

for dt in (np.float64, np.float32):
    A = rng.standard_normal((B, K, V)).astype(dt) * 0.01     # dlgB
    Bm = rng.standard_normal((B, K, D)).astype(dt) * 0.01    # dsel
    emb = (rng.standard_normal((V, D)) * 0.01).astype(dt)
    Wa = (rng.standard_normal((H, V)) * 0.01).astype(dt)
    print("== dtype %s" % np.dtype(dt).name)

    # 1) bkv,bkd->vd      == (A.reshape(B*K,V).T @ Bm.reshape(B*K,D))
    e1 = np.einsum("bkv,bkd->vd", A, Bm, optimize=True)
    m1 = A.reshape(B * K, V).T @ Bm.reshape(B * K, D)
    d1 = float(np.max(np.abs(e1 - m1)) / (np.max(np.abs(e1)) + 1e-30))
    t_e1, t_m1 = t(lambda: np.einsum("bkv,bkd->vd", A, Bm, optimize=True)), t(lambda: A.reshape(B*K,V).T @ Bm.reshape(B*K,D))
    print("  1 bkv,bkd->vd   rel diff %.3e  einsum %.4fs  matmul %.4fs  speedup %.2fx" % (d1, t_e1, t_m1, t_e1/t_m1))

    # 2) bkv,vd->bkd      == (A.reshape(B*K,V) @ emb).reshape(B,K,D)
    e2 = np.einsum("bkv,vd->bkd", A, emb, optimize=True)
    m2 = (A.reshape(B * K, V) @ emb).reshape(B, K, D)
    d2 = float(np.max(np.abs(e2 - m2)) / (np.max(np.abs(e2)) + 1e-30))
    t_e2, t_m2 = t(lambda: np.einsum("bkv,vd->bkd", A, emb, optimize=True)), t(lambda: (A.reshape(B*K,V) @ emb).reshape(B,K,D))
    print("  2 bkv,vd->bkd   rel diff %.3e  einsum %.4fs  matmul %.4fs  speedup %.2fx" % (d2, t_e2, t_m2, t_e2/t_m2))

    # 3) bkv,hv->bkh      == (A.reshape(B*K,V) @ Wa.T).reshape(B,K,H)
    e3 = np.einsum("bkv,hv->bkh", A, Wa, optimize=True)
    m3 = (A.reshape(B * K, V) @ Wa.T).reshape(B, K, H)
    d3 = float(np.max(np.abs(e3 - m3)) / (np.max(np.abs(e3)) + 1e-30))
    t_e3, t_m3 = t(lambda: np.einsum("bkv,hv->bkh", A, Wa, optimize=True)), t(lambda: (A.reshape(B*K,V) @ Wa.T).reshape(B,K,H))
    print("  3 bkv,hv->bkh   rel diff %.3e  einsum %.4fs  matmul %.4fs  speedup %.2fx" % (d3, t_e3, t_m3, t_e3/t_m3))
    print("  total: einsum %.4fs  matmul %.4fs  speedup %.2fx" % (t_e1+t_e2+t_e3, t_m1+t_m2+t_m3, (t_e1+t_e2+t_e3)/(t_m1+t_m2+t_m3)))
    print("  equivalence: %s" % ("MATCH" if max(d1,d2,d3) < 1e-5 else "DOES NOT MATCH - rewrite is wrong"))
