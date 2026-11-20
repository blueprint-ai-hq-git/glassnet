"""Bisect the cell backward error by controlling WHICH timesteps carry loss weight on T=2.

If only the last step carries weight and it is correct, the fault is in the flowing gradient. If only the FIRST step carries weight and it is wrong, the fault is in how a
later step's gates depend on the earlier state - which is the carry path the T=1-exact result pointed at.
"""
import sys, numpy as np
sys.path.insert(0, "/run/media/yahya/HARD DISK 4/GlassNet")
from lens import cell as C
d, H, T = 4, 3, 2
rng = np.random.default_rng(0)
P = C.init(d, H, seed=0)
xs = rng.standard_normal((T, d)) * 0.5

def check(w):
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
            e = abs((fp - fm) / (2 * eps) - g[k][i])
            if e > worst: worst, where = e, "%s%s" % (k, i)
    return worst, where

cases = {
    "w=[0,1] last only": np.array([[0., 0., 0.], [1., 1., 1.]]),
    "w=[1,0] first only": np.array([[1., 1., 1.], [0., 0., 0.]]),
    "w=[1,1] equal": np.array([[1., 1., 1.], [1., 1., 1.]]),
    "w=[1,1.1] ramp": np.array([[1., 1., 1.], [1.1, 1.1, 1.1]]),
}
for name, w in cases.items():
    err, where = check(w)
    print("%-20s worst abs %.3e at %-10s %s" % (name, err, where, "PASS" if err < 1e-6 else "FAIL"))
