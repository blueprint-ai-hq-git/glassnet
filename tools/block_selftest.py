ROOT = os.path.dirname(os.path.abspath(__file__))  # resolved from this file; no machine path
import os
"""Block-level certification: does the composed block have correct gradients, start as a no-op, and actually learn?

Three checks, because each has failed separately this week:
  1. every parameter's gradient against finite differences (ops correct in isolation can still be composed wrongly)
  2. step-0: a zero-init block must return its input unchanged
  3. it must LEARN: a causal block should learn to report the previous position's vector, which is impossible without attention
"""
import sys, numpy as np
sys.path.insert(0, ROOT)
from lens import block as B

rng = np.random.default_rng(0)
D = np.float64
d, ff, H, G, T = 8, 16, 2, 1, 5

P = B.make_block(d, ff, H, G, rng=np.random.default_rng(1), out_zero=False)
for k in ("Wq", "Wk", "Wv", "Wo", "Wg", "Wu", "Wd", "n1", "n2", "g3"):
    P[k] = P[k].astype(D)
P["g3"] = np.full(d, 0.5, dtype=D)   # a VECTOR (one gain per feature); scalar would crash the numeric loop
P["alpha"] = D(1.0)
x = rng.standard_normal((T, d)).astype(D)
pos = np.arange(T, dtype=D)
dy = rng.standard_normal((T, d)).astype(D)

def loss_of():
    y, _ = B.forward(P, x, pos)
    return float((y * dy).sum())

y, cache = B.forward(P, x, pos)
dx_a, gr = B.backward(P, cache, dy)

print("1. BLOCK-LEVEL GRADIENT CHECK (finite differences, every parameter)")
ok = True
eps = 1e-6
for name in ("Wq", "Wk", "Wv", "Wo", "Wg", "Wu", "Wd", "n1", "n2", "g3"):
    arr = P[name]
    num = np.zeros_like(arr)
    it = np.nditer(arr, flags=["multi_index"])
    for _ in it:
        i = it.multi_index
        old = arr[i]
        arr[i] = old + eps; fp = loss_of()
        arr[i] = old - eps; fm = loss_of()
        arr[i] = old
        num[i] = (fp - fm) / (2 * eps)
    err = float(np.max(np.abs(gr[name] - num)))
    scale = float(np.max(np.abs(gr[name]) + np.abs(num))) or 1.0
    good = err < 1e-7 and err / scale < 1e-8
    ok &= good
    print("   %-4s max abs err %.3e  rel %.3e  %s" % (name, err, err / scale, "PASS" if good else "FAIL"))

print("2. STEP-0: a zero-init block must change nothing")
P0 = B.make_block(d, ff, H, G, rng=np.random.default_rng(2), out_zero=True)
for k in ("Wq", "Wk", "Wv", "Wo", "Wg", "Wu", "Wd", "n1", "n2"):
    P0[k] = P0[k].astype(D)  # g3 stays zero, which is what makes step 0 exact
P0["alpha"] = D(1.0)
y0, _ = B.forward(P0, x, pos)
d0 = float(np.max(np.abs(y0 - x)))
print("   max |block(x) - x| = %.3e  -> %s" % (d0, "no-op" if d0 < 1e-12 else "NOT a no-op"))
ok &= d0 < 1e-12

print("3. DOES IT LEARN? causal block must report the PREVIOUS position's vector")
Pb = B.make_block(d, ff, H, G, rng=np.random.default_rng(3), out_zero=False)
for k in ("Wq", "Wk", "Wv", "Wo", "Wg", "Wu", "Wd", "n1", "n2"):
    Pb[k] = Pb[k].astype(D)
Pb["alpha"] = D(1.0)
lr = D(0.02)
def batch(n=8):
    xs = rng.standard_normal((n, T, d)).astype(D)
    tgt = np.concatenate([np.zeros((n, 1, d)), xs[:, :-1, :]], axis=1)   # target = previous position
    return xs, tgt
xs, tgt = batch(32)
def total_loss():
    s = 0.0
    for i in range(len(xs)):
        y, _ = B.forward(Pb, xs[i], pos)
        s += float(((y - tgt[i]) ** 2).mean())
    return s / len(xs)
first = total_loss()
for step in range(400):
    gsum = {k: np.zeros_like(Pb[k]) for k in ("Wq", "Wk", "Wv", "Wo", "Wg", "Wu", "Wd", "n1", "n2")}
    for i in range(len(xs)):
        y, cache = B.forward(Pb, xs[i], pos)
        dyb = 2 * (y - tgt[i]) / y.size
        _, g = B.backward(Pb, cache, dyb)
        for k in gsum:
            gsum[k] += g[k]
    for k in gsum:
        Pb[k] -= lr * gsum[k] / len(xs)
last = total_loss()
print("   loss before %.6f -> after 400 SGD steps %.6f  (%.1f%% reduction)" % (first, last, 100 * (1 - last / first)))
learned = last < 0.5 * first
ok &= learned
print()
print("VERDICT: %s" % ("BLOCK CERTIFIED: gradients correct, starts as a no-op, and it learns" if ok else "PROBLEM - see FAIL lines above"))
