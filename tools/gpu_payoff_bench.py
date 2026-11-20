"""Would porting the scan family to CuPy actually pay? Measure before writing 247 lines.

The forward is a PYTHON LOOP over T=128 timesteps, each doing two small matmuls (B,128)@(128,256) and (B,256)@(256,256) plus a tanh. Small ops in a long loop are
the case where a GPU usually LOSES, because every iteration pays kernel-launch and synchronisation overhead while the arithmetic is microseconds. The project has
already recorded this exact failure once: hand-written CUDA kernels in a per-op loop measured 0.69x, slower than the CPU.

So: time the loop on CPU (numpy) and on GPU (cupy) with the real shapes from scan_direct_batched.py, forward and backward.
"""
import time, numpy as np
B, T, D, H = 32, 128, 128, 256
rng = np.random.default_rng(0)
xs = rng.standard_normal((B, T, D)).astype(np.float32)
Wx = (rng.standard_normal((D, H)) * 0.09).astype(np.float32)
Wh = (rng.standard_normal((H, H)) * 0.06).astype(np.float32)
b  = np.zeros(H, dtype=np.float32)
hs = np.zeros((B, T + 1, H), dtype=np.float32)

def fwd_np():
    h = np.zeros((B, H), dtype=np.float32)
    for t in range(T):
        h = np.tanh(xs[:, t] @ Wx + h @ Wh + b)
        hs[:, t + 1] = h
    return h

def bwd_np():
    da = np.full((B, H), 0.01, dtype=np.float32)
    gWx = np.zeros_like(Wx); gWh = np.zeros_like(Wh)
    for t in range(T):
        gWx += xs[:, t].T @ da
        gWh += hs[:, t].T @ da
        da = da @ Wh.T   # through the RECURRENT matrix: keeps (B,H). Propagating through Wx.T collapses it to (B,D) -- my first version did exactly that

def timeit(fn, reps=3):
    fn()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter(); fn(); ts.append(time.perf_counter() - t0)
    return min(ts)

c_f = timeit(fwd_np); c_b = timeit(bwd_np)
print("CPU (numpy, 1 thread-ish):   forward %.3f s   backward %.3f s   total %.3f s" % (c_f, c_b, c_f + c_b))
print("  per timestep: forward %.2f ms" % (c_f / T * 1000))

import cupy as cp
gxs = cp.asarray(xs); gWx = cp.asarray(Wx); gWh = cp.asarray(Wh); gb = cp.asarray(b)
ghs = cp.zeros((B, T + 1, H), dtype=cp.float32)

def fwd_gp():
    h = cp.zeros((B, H), dtype=cp.float32)
    for t in range(T):
        h = cp.tanh(gxs[:, t] @ gWx + h @ gWh + gb)
        ghs[:, t + 1] = h
    cp.cuda.Stream.null.synchronize()
    return h

def bwd_gp():
    da = cp.full((B, H), 0.01, dtype=cp.float32)
    gWx2 = cp.zeros_like(gWx); gWh2 = cp.zeros_like(gWh)
    for t in range(T):
        gWx2 += gxs[:, t].T @ da
        gWh2 += ghs[:, t].T @ da
        da = da @ gWh.T   # same recurrent-matrix fix as the numpy path
    cp.cuda.Stream.null.synchronize()

g_f = timeit(fwd_gp); g_b = timeit(bwd_gp)
print("GPU (cupy):                  forward %.3f s   backward %.3f s   total %.3f s" % (g_f, g_b, g_f + g_b))
print("  per timestep: forward %.2f ms  (includes launch + sync)" % (g_f / T * 1000))
print()
sp = (c_f + c_b) / (g_f + g_b)
print("SPEEDUP from porting this loop to GPU: %.2fx  -> %s" % (
    sp, "GPU WINS" if sp > 1.2 else ("GPU LOSES" if sp < 0.83 else "a wash")))
print()
# the comparison that matters: if the loop were expressed as ONE batched matmul instead
X2 = xs.reshape(-1, D); W2 = Wx
c1 = timeit(lambda: np.tanh(X2 @ W2))
gX2 = cp.asarray(X2); gW2 = cp.asarray(W2)
g1 = timeit(lambda: (cp.tanh(gX2 @ gW2), cp.cuda.Stream.null.synchronize()))
print("off-loop reference, ONE batched (%d,%d)@(%d,%d) matmul:" % (X2.shape[0], D, D, H))
print("  CPU %.4f s   GPU %.4f s   speedup %.2fx" % (c1, g1, c1 / max(g1, 1e-9)))
print("  -> on BULK matmul the GPU is fine. The loop, not the array library, is the problem.")
