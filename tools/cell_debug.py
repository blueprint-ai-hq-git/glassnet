"""Isolate the cell backward error: T=1 should be trivially correct, so start there."""
import sys, numpy as np
sys.path.insert(0, "/run/media/yahya/HARD DISK 4/GlassNet")
from lens import cell as C
d, H = 4, 3
rng = np.random.default_rng(0)
P = C.init(d, H, seed=0)

for T in (1, 2, 3):
    xs = rng.standard_normal((T, d)) * 0.5
    w = np.linspace(1.0, 1.0 + 0.1 * (T - 1), T)[:, None] * np.ones((1, H))
    cs, cache = C.forward(P, xs, H)
    g = C.backward(P, cache, w)
    eps = 1e-6
    worst = (0, "", 0, 0)
    for k in sorted(P):
        arr = P[k]
        it = np.nditer(arr, flags=["multi_index"])
        for _ in it:
            i = it.multi_index
            old = arr[i]
            arr[i] = old + eps
            fp = float((C.forward(P, xs, H)[0] * w).sum())
            arr[i] = old - eps
            fm = float((C.forward(P, xs, H)[0] * w).sum())
            arr[i] = old
            num = (fp - fm) / (2 * eps)
            ana = g[k][i]
            if abs(num - ana) > worst[0]:
                worst = (abs(num - ana), "%s%s" % (k, i), num, ana)
    print("T=%d  worst abs diff %.3e at %-10s numeric %+.6f analytic %+.6f" % (
        T, worst[0], worst[1], worst[2], worst[3]))
