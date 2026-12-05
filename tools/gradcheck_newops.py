"""Gradient checks for the four ops a transformer block needs before any architecture code is written.

Rule this project has paid for repeatedly: a new op gets its analytic gradient derived, checked against finite differences in float64, and only then enters the
engine. Today's ops are the ones a standard block needs and our current model lacks entirely:

  1. RMSNorm with a learnable gain
  2. RoPE (rotary position embedding) applied to q and k
  3. SwiGLU MLP: down(silu(gate(x)) * up(x))
  4. Grouped-query attention: H query heads sharing G key/value heads, causal mask

Each check perturbs every entry of every input separately in central differences, compares against the analytic backward, and reports the worst relative error. A
check that cannot fail is not a check, so the harness is also run once with the analytic gradient deliberately corrupted, and it must FAIL that run.
"""
import numpy as np

rng = np.random.default_rng(0)
D = np.float64
EPS = 1e-6

def numeric_grad(f, x, eps=EPS):
    g = np.zeros_like(x)
    it = np.nditer(x, flags=["multi_index"])
    for _ in it:
        i = it.multi_index
        old = x[i]
        x[i] = old + eps; fp = f()
        x[i] = old - eps; fm = f()
        x[i] = old
        g[i] = (fp - fm) / (2 * eps)
    return g

def report(name, analytic, numeric):
    """Judge on ABSOLUTE error, with relative error reported for information only.

    Why the change: the first version passed/failed on max relative error with a 1e-12 denominator. Attention's d/dx has entries that are legitimately near zero,
    so one such entry reported 9.8e-05 relative error while the absolute error was 9.5e-09 and an eps sweep (1e-4 .. 1e-7) showed the analytic gradient tracking
    the numeric one at every step size. That was a fragile metric, not a wrong gradient - and a metric that fails on correct code is as damaging as one that
    passes bad code.
    """
    a, n = np.asarray(analytic, dtype=D), np.asarray(numeric, dtype=D)
    abs_err = float(np.max(np.abs(a - n)))
    scale = float(np.max(np.abs(a) + np.abs(n))) or 1.0
    rel = abs_err / scale
    ok = abs_err < 1e-7 and rel < 1e-8
    print("  %-28s max abs err %.3e   rel-to-scale %.3e   %s" % (name, abs_err, rel, "PASS" if ok else "FAIL"))
    return ok

# ---------------------------------------------------------------- 1. RMSNorm
def rmsnorm_fwd(x, g, eps=1e-6):
    r = np.sqrt((x * x).mean(axis=-1, keepdims=True) + eps)
    y = g * x / r
    return y, (x, g, r)

def rmsnorm_bwd(dy, cache):
    # y_i = g_i x_i / r with r = sqrt(mean(x^2)+eps), so dy_i/dx_j = delta_ij/r - x_i x_j/(n r^3).
    # Therefore dL/dx_j = g_j dy_j / r - x_j/(n r^3) * sum_i(g_i dy_i x_i), and dL/dg_i = sum_rows (dy_i x_i / r).
    x, g, r = cache
    n = x.shape[-1]
    t = (g * dy * x).sum(axis=-1, keepdims=True)
    dx = g * dy / r - x * t / (n * r ** 3)
    dg = (dy * x / r).sum(axis=0)
    return dx, dg

# ---------------------------------------------------------------- 2. RoPE
def rope_fwd(x, pos, theta=1e6):
    # x: (T, H, Dh) rotated in adjacent pairs
    T, H, Dh = x.shape
    half = Dh // 2
    inv = theta ** (-np.arange(half) / half)
    ang = pos[:, None] * inv[None, :]                     # (T, half)
    c, s = np.cos(ang)[:, None, :], np.sin(ang)[:, None, :]
    x1, x2 = x[..., :half], x[..., half:]
    y = np.concatenate([x1 * c - x2 * s, x1 * s + x2 * c], axis=-1)
    return y, (c, s)

def rope_bwd(dy, cache):
    c, s = cache
    half = dy.shape[-1] // 2
    d1, d2 = dy[..., :half], dy[..., half:]
    return np.concatenate([d1 * c + d2 * s, -d1 * s + d2 * c], axis=-1)

# ---------------------------------------------------------------- 3. SwiGLU
def silu(x): return x / (1.0 + np.exp(-x))
def dsilu(x):
    s = 1.0 / (1.0 + np.exp(-x))
    return s * (1.0 + x * (1.0 - s))

def swiglu_fwd(x, Wg, Wu, Wd):
    a = x @ Wg; b = x @ Wu
    h = silu(a) * b
    return h @ Wd, (x, Wg, Wu, Wd, a, b, h)

def swiglu_bwd(dy, cache):
    x, Wg, Wu, Wd, a, b, h = cache
    dWd = h.T @ dy
    dh = dy @ Wd.T
    da = dh * b * dsilu(a)
    db = dh * silu(a)
    dWg, dWu, dx = x.T @ da, x.T @ db, da @ Wg.T + db @ Wu.T
    return dx, dWg, dWu, dWd

# ---------------------------------------------------------------- 4. GQA attention
def gqa_fwd(x, Wq, Wk, Wv, Wo, H, G, Dh, causal=True):
    T, d = x.shape
    q = (x @ Wq).reshape(T, H, Dh)
    k = (x @ Wk).reshape(T, G, Dh)
    v = (x @ Wv).reshape(T, G, Dh)
    rep = H // G
    k2 = np.repeat(k, rep, axis=1); v2 = np.repeat(v, rep, axis=1)
    sc = np.einsum("thd,shd->hts", q, k2) / np.sqrt(Dh)
    if causal:
        mask = np.triu(np.ones((T, T), dtype=bool), k=1)
        sc = np.where(mask[None], -1e30, sc)
    sc = sc - sc.max(axis=-1, keepdims=True)
    p = np.exp(sc); p = p / p.sum(axis=-1, keepdims=True)
    o = np.einsum("hts,shd->thd", p, v2).reshape(T, H * Dh)
    y = o @ Wo
    return y, (x, Wq, Wk, Wv, Wo, H, G, Dh, q, k, v, k2, v2, p, o, causal, T)

def gqa_bwd(dy, cache):
    x, Wq, Wk, Wv, Wo, H, G, Dh, q, k, v, k2, v2, p, o, causal, T = cache
    dWo = o.T @ dy
    do = (dy @ Wo.T).reshape(T, H, Dh)
    dp = np.einsum("thd,shd->hts", do, v2)
    dv2 = np.einsum("hts,thd->shd", p, do)
    ds = p * (dp - (dp * p).sum(axis=-1, keepdims=True)) / np.sqrt(Dh)
    dq = np.einsum("hts,shd->thd", ds, k2)
    dk2 = np.einsum("hts,thd->shd", ds, q)
    rep = H // G
    dk = dk2.reshape(T, G, rep, Dh).sum(axis=2)
    dv = dv2.reshape(T, G, rep, Dh).sum(axis=2)
    dWq = x.T @ dq.reshape(T, H * Dh)
    dWk = x.T @ dk.reshape(T, G * Dh)
    dWv = x.T @ dv.reshape(T, G * Dh)
    dx = (dq.reshape(T, H * Dh) @ Wq.T) + (dk.reshape(T, G * Dh) @ Wk.T) + (dv.reshape(T, G * Dh) @ Wv.T)
    return dx, dWq, dWk, dWv, dWo

ok = True

print("1. RMSNorm (x 4x7, gain 7)")
x = rng.standard_normal((4, 7)).astype(D); g = rng.standard_normal(7).astype(D)
y, c = rmsnorm_fwd(x, g)
dy = rng.standard_normal(y.shape).astype(D)
L = lambda: float((rmsnorm_fwd(x, g)[0] * dy).sum())
dx_a, dg_a = rmsnorm_bwd(dy, c)
ok &= report("d/dx", dx_a, numeric_grad(L, x))
ok &= report("d/dgain", dg_a, numeric_grad(L, g))

print("2. RoPE (T=5, H=2, Dh=8)")
x = rng.standard_normal((5, 2, 8)).astype(D); pos = np.arange(5, dtype=D)
y, c = rope_fwd(x, pos)
dy = rng.standard_normal(y.shape).astype(D)
L = lambda: float((rope_fwd(x, pos)[0] * dy).sum())
ok &= report("d/dx", rope_bwd(dy, c), numeric_grad(L, x))

print("3. SwiGLU (x 3x6, ff=5)")
x = rng.standard_normal((3, 6)).astype(D)
Wg, Wu = rng.standard_normal((6, 5)).astype(D), rng.standard_normal((6, 5)).astype(D)
Wd = rng.standard_normal((5, 6)).astype(D)
y, c = swiglu_fwd(x, Wg, Wu, Wd)
dy = rng.standard_normal(y.shape).astype(D)
L = lambda: float((swiglu_fwd(x, Wg, Wu, Wd)[0] * dy).sum())
dx_a, dWg_a, dWu_a, dWd_a = swiglu_bwd(dy, c)
ok &= report("d/dx", dx_a, numeric_grad(L, x))
ok &= report("d/dWgate", dWg_a, numeric_grad(L, Wg))
ok &= report("d/Wup", dWu_a, numeric_grad(L, Wu))
ok &= report("d/Wdown", dWd_a, numeric_grad(L, Wd))

print("4. GQA attention (T=4, d=8, H=2, G=1, Dh=4, causal)")
x = rng.standard_normal((4, 8)).astype(D)
Wq = rng.standard_normal((8, 8)).astype(D); Wk = rng.standard_normal((8, 4)).astype(D)
Wv = rng.standard_normal((8, 4)).astype(D); Wo = rng.standard_normal((8, 8)).astype(D)
y, c = gqa_fwd(x, Wq, Wk, Wv, Wo, 2, 1, 4)
dy = rng.standard_normal(y.shape).astype(D)
L = lambda: float((gqa_fwd(x, Wq, Wk, Wv, Wo, 2, 1, 4)[0] * dy).sum())
dx_a, dWq_a, dWk_a, dWv_a, dWo_a = gqa_bwd(dy, c)
ok &= report("d/dx", dx_a, numeric_grad(L, x))
ok &= report("d/Wq", dWq_a, numeric_grad(L, Wq))
ok &= report("d/Wk", dWk_a, numeric_grad(L, Wk))
ok &= report("d/Wv", dWv_a, numeric_grad(L, Wv))
ok &= report("d/Wo", dWo_a, numeric_grad(L, Wo))

print()
print("5. HARNESS SELF-TEST - a deliberately wrong gradient must FAIL")
x = rng.standard_normal((3, 5)).astype(D); g = rng.standard_normal(5).astype(D)
y, c = rmsnorm_fwd(x, g)
dy = rng.standard_normal(y.shape).astype(D)
L = lambda: float((rmsnorm_fwd(x, g)[0] * dy).sum())
dx_a, _ = rmsnorm_bwd(dy, c)
corrupt = dx_a * 1.001
caught = not report("corrupted d/dx (must FAIL)", corrupt, numeric_grad(L, x))
print()
print("VERDICT: %s" % ("ALL OPS GRADIENT-CORRECT, and the harness catches a 0.1% error" if (ok and caught) else "PROBLEM - see FAIL lines above"))
