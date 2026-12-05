ROOT = os.path.dirname(os.path.abspath(__file__))  # resolved from this file; no machine path
import os
"""Gradient check at T = 1, 2, 3, 8, 32 - the lengths the project requires before an arm may use the cell."""
import sys, numpy as np
sys.path.insert(0, ROOT)
from lens import cell as C
d, H = 6, 5
rng = np.random.default_rng(0)
P = C.init(d, H, seed=0)
print("%4s %12s %-12s %s" % ("T", "worst err", "where", "verdict"))
allpass = True
for T in (1, 2, 3, 8, 16, 32):
    xs = rng.standard_normal((T, d)) * 0.5
    w = np.linspace(0.7, 1.3, T)[:, None] * np.ones((1, H))
    cs, cache = C.forward(P, xs, H)
    g = C.backward(P, cache, w)
    eps = 1e-6
    worst = 0.0; where = ""
    for k in sorted(P):
        arr = P[k]
        it = np.nditer(arr, flags=["multi_index"])
        for _ in it:
            i = it.multi_index
            old = arr[i]
            arr[i] = old + eps; fp = float((C.forward(P, xs, H)[0] * w).sum())
            arr[i] = old - eps; fm = float((C.forward(P, xs, H)[0] * w).sum())
            arr[i] = old
            num = (fp - fm) / (2 * eps)
            denom = max(1e-8, abs(num), abs(g[k][i]))
            e = abs(num - g[k][i]) / denom
            if e > worst: worst, where = e, "%s%s" % (k, i)
    ok = worst < 1e-5
    allpass &= ok
    print("%4d %12.3e %-12s %s" % (T, worst, where, "PASS" if ok else "FAIL"))
print()
print("VERDICT: %s" % ("CELL CERTIFIED at every required length" if allpass else "STILL FAILING"))
