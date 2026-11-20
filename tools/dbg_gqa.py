import numpy as np
exec(open("tools/gradcheck_newops.py").read().split("ok = True")[0])
rng = np.random.default_rng(0)
D = np.float64
x = rng.standard_normal((4, 8)).astype(D)
Wq = rng.standard_normal((8, 8)).astype(D); Wk = rng.standard_normal((8, 4)).astype(D)
Wv = rng.standard_normal((8, 4)).astype(D); Wo = rng.standard_normal((8, 8)).astype(D)
y, c = gqa_fwd(x, Wq, Wk, Wv, Wo, 2, 1, 4)
dy = rng.standard_normal(y.shape).astype(D)
dx_a = gqa_bwd(dy, c)[0]
L = lambda: float((gqa_fwd(x, Wq, Wk, Wv, Wo, 2, 1, 4)[0] * dy).sum())
dx_n = numeric_grad(L, x)
diff = np.abs(dx_a - dx_n)
i = np.unravel_index(np.argmax(diff), diff.shape)
print("max abs diff %.3e at %s" % (diff.max(), i))
print("analytic %.9f  numeric %.9f  |a|+|n| %.3e" % (dx_a[i], dx_n[i], abs(dx_a[i]) + abs(dx_n[i])))
print("worst relative %.3e" % float(np.max(diff / (np.abs(dx_a) + np.abs(dx_n) + 1e-12))))
print("per-entry abs diff, first row:", np.array2string(diff[0], precision=2))
# is the error confined to the LAST position (which sees the whole sequence)?
print("row max diffs:", np.array2string(diff.max(axis=1), precision=3))
# try a larger eps to see whether this is finite-difference noise
for eps in [1e-4, 1e-5, 1e-6, 1e-7]:
    dx_n2 = numeric_grad(L, x, eps=eps)
    print("eps %.0e -> max abs diff %.3e" % (eps, np.abs(dx_a - dx_n2).max()))
