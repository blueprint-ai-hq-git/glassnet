"""Are the block's six einsums worth optimizing? Measure, at the real block width (d=1024, heads=16, ff=4096).

The block is certified and its outputs are verified by tools/block_selftest.py, so any change must be re-certified there. This only decides whether the change is worth making.
"""
import time, numpy as np
d, h, kvh, ff, T, B = 1024, 16, 4, 4096, 32, 8
rng = np.random.default_rng(0)
x = rng.standard_normal((T, d)).astype(np.float32)
W = {k: (rng.standard_normal(s) * 0.02).astype(np.float32) for k, s in
     [("Wq", (d, d)), ("Wk", (d, kvh * (d // h))), ("Wv", (d, kvh * (d // h))), ("Wo", (d, d)), ("Wg", (d, ff)), ("Wu", (ff, d)), ("Wd", (ff, d))]}

def t(fn, reps=3):
    fn(); best = 1e9
    for _ in range(reps):
        t0 = time.perf_counter(); fn(); best = min(best, time.perf_counter() - t0)
    return best

cases = {
    "qkv proj (T,d)@(d,d)": (lambda: x @ W["Wq"], None),
    "attn scores bhtd,bhsd->bhts": (lambda: np.einsum("bhtd,bhsd->bhts", np.zeros((B, h, T, d//h), np.float32), np.zeros((B, h, T, d//h), np.float32)), "small"),
    "swiglu (T,d)@(d,ff)": (lambda: x @ W["Wg"], None),
}
for name, (f0, _) in cases.items():
    print("%-30s %.5fs" % (name, t(f0)))
print()
# the shape that matters: attention scores over T=32 at full width, batched
q = rng.standard_normal((B, h, T, d // h)).astype(np.float32) * 0.1
k = rng.standard_normal((B, h, T, d // h)).astype(np.float32) * 0.1
a0 = t(lambda: np.einsum("bhtd,bhsd->bhts", q, k))
a1 = t(lambda: np.einsum("bhtd,bhsd->bhts", q, k, optimize=True))
print("attention scores bhtd,bhsd->bhts: default %.5fs  optimize %.5fs  speedup %.2fx" % (a0, a1, a0/max(a1,1e-9)))
big = (T * d) @ (d * ff) * 2 * 2
print()
print("for scale: one swiglu matmul alone is (T=%d,d=%d)@(d=%d,ff=%d) = %.2f GFLOP" % (T, d, d, ff, (T*d*ff*2)/1e9))
