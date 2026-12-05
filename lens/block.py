"""A transformer block as trainable code: pre-norm attention and pre-norm SwiGLU, both residual, with explicit backward.

Every op inside was certified against finite differences in tools/gradcheck_newops.py (max abs err 1e-8 or better). This module composes them and is certified
again at BLOCK level in tools/block_selftest.py, because ops that are correct in isolation can still be composed wrongly - which has already happened twice this
week, once in the RMSNorm backward and once in a gate test that could not distinguish open from closed.

Deliberately plain NumPy with an explicit parameter dict so the arithmetic is readable line by line. The engine's autograd is not used here: this is the reference
implementation the engine version will be checked against.
"""
import numpy as np

def _init(rng, shape, scale):
    return (rng.standard_normal(shape) * scale).astype(np.float32)

def make_block(d, ff, heads, kv_heads, rng=None, out_zero=True):
    """out_zero=True gives step-0 equivalence: the block adds exactly nothing until trained."""
    rng = rng or np.random.default_rng(0)
    dh = d // heads
    s = 1.0 / np.sqrt(d)
    return {
        "n1": np.ones(d, dtype=np.float32),
        "Wq": _init(rng, (d, heads * dh), s),
        "Wk": _init(rng, (d, kv_heads * dh), s),
        "Wv": _init(rng, (d, kv_heads * dh), s),
        "Wo": np.zeros((heads * dh, d), dtype=np.float32) if out_zero else _init(rng, (heads * dh, d), s),
        "n2": np.ones(d, dtype=np.float32),
        "Wg": _init(rng, (d, ff), s),
        "Wu": _init(rng, (d, ff), s),
        "Wd": np.zeros((ff, d), dtype=np.float32) if out_zero else _init(rng, (ff, d), s),
        "alpha": np.float32(1.0),
        # g3 blends the block output toward a normalised version of itself, starting at ZERO so the block is still an exact no-op at step 0.
        # Why it exists: the concatenated block output feeds a 32768->53 projection with nothing controlling its scale, and that is where the pilot's overflow
        # came from. A plain RMSNorm there would rescale even when the block contributes nothing and would break step-0 equivalence; a zero-gain blend keeps both
        # properties - exact no-op, and scale under control as the gain grows.
        "g3": np.zeros(d, dtype=np.float32),
        "_d": d, "_ff": ff, "_h": heads, "_g": kv_heads, "_dh": dh,
    }

def _rmsnorm(x, g, eps=1e-6):
    r = np.sqrt((x * x).mean(axis=-1, keepdims=True) + eps)
    return g * x / r, r

def _rope(x, pos, theta=1e6):
    T, H, dh = x.shape
    half = dh // 2
    inv = theta ** (-np.arange(half) / half)
    ang = pos[:, None] * inv[None, :]
    c, s = np.cos(ang)[:, None, :], np.sin(ang)[:, None, :]
    x1, x2 = x[..., :half], x[..., half:]
    return np.concatenate([x1 * c - x2 * s, x1 * s + x2 * c], axis=-1), (c, s)

def _rope_bwd(dy, cache):
    c, s = cache
    half = dy.shape[-1] // 2
    d1, d2 = dy[..., :half], dy[..., half:]
    return np.concatenate([d1 * c + d2 * s, -d1 * s + d2 * c], axis=-1)

def _silu(x):
    return x / (1.0 + np.exp(-x))

def _dsilu(x):
    s = 1.0 / (1.0 + np.exp(-x))
    return s * (1.0 + x * (1.0 - s))

def forward(P, x, pos):
    """x: (T, d) -> y: (T, d). Returns y and the cache needed by backward."""
    T = x.shape[0]
    d, h, g, dh = P["_d"], P["_h"], P["_g"], P["_dh"]
    xn, r1 = _rmsnorm(x, P["n1"])
    q = (xn @ P["Wq"]).reshape(T, h, dh)
    k = (xn @ P["Wk"]).reshape(T, g, dh)
    v = (xn @ P["Wv"]).reshape(T, g, dh)
    q_r, cq = _rope(q, pos)
    k_r, ck = _rope(k, pos)
    rep = h // g
    k2 = np.repeat(k_r, rep, axis=1)
    v2 = np.repeat(v, rep, axis=1)
    sc = np.einsum("thd,shd->hts", q_r, k2) / np.sqrt(dh)
    mask = np.triu(np.ones((T, T), dtype=bool), k=1)
    sc = np.where(mask[None], -1e30, sc)
    sc = sc - sc.max(axis=-1, keepdims=True)
    p = np.exp(sc)
    p = p / p.sum(axis=-1, keepdims=True)
    o = np.einsum("hts,shd->thd", p, v2).reshape(T, h * dh)
    attn_out = (o @ P["Wo"]) * P["alpha"]
    x1 = x + attn_out
    xn2, r2 = _rmsnorm(x1, P["n2"])
    a = xn2 @ P["Wg"]
    b = xn2 @ P["Wu"]
    hmid = _silu(a) * b
    mlp_out = (hmid @ P["Wd"]) * P["alpha"]
    y_base = x1 + mlp_out
    nrm, r3 = _rmsnorm(y_base, np.ones_like(P["g3"]))
    y = y_base + P["g3"] * (nrm - y_base)
    cache = dict(x=x, xn=xn, r1=r1, q=q, q_r=q_r, cq=cq, k=k, k_r=k_r, ck=ck, v=v, k2=k2, v2=v2,
                 p=p, o=o, x1=x1, xn2=xn2, r2=r2, a=a, b=b, hmid=hmid, pos=pos, T=T,
                 y_base=y_base, nrm=nrm, r3=r3)
    return y, cache

def backward(P, cache, dy):
    d, h, g, dh = P["_d"], P["_h"], P["_g"], P["_dh"]
    T = cache["T"]
    gr = {}
    # Un-blend: y = y_base + g3 * (nrm(y_base) - y_base). g3's gradient is the projection onto that direction;
    # dy_base = dy * (1 - g3) + g3 * d(nrm)
    y_base, nrm, r3 = cache["y_base"], cache["nrm"], cache["r3"]
    g3 = P["g3"]
    nb = y_base.shape[-1]
    gr["g3"] = (dy * (nrm - y_base)).sum(axis=0)
    d_nrm = dy * g3
    t3 = (d_nrm * y_base).sum(axis=-1, keepdims=True)
    d_yb_from_nrm = d_nrm / r3 - y_base * t3 / (nb * r3 ** 3)
    dy = dy * (1.0 - g3) + d_yb_from_nrm
    # SwiGLU branch: y_base = x1 + alpha * (hmid @ Wd)
    gr["Wd"] = (cache["hmid"].T @ dy) * P["alpha"]
    dhmid = (dy @ P["Wd"].T) * P["alpha"]
    da = dhmid * cache["b"] * _dsilu(cache["a"])
    db = dhmid * _silu(cache["a"])
    gr["Wg"] = cache["xn2"].T @ da
    gr["Wu"] = cache["xn2"].T @ db
    dxn2 = da @ P["Wg"].T + db @ P["Wu"].T
    # RMSNorm 2
    x1, r2 = cache["x1"], cache["r2"]
    n = x1.shape[-1]
    gr["n2"] = (dxn2 * x1 / r2).sum(axis=0)
    t2 = (P["n2"] * dxn2 * x1).sum(axis=-1, keepdims=True)
    dx1 = dy + P["n2"] * dxn2 / r2 - x1 * t2 / (n * r2 ** 3)
    # attention branch: x1 = x + alpha * (o @ Wo)
    gr["Wo"] = (cache["o"].T @ dx1) * P["alpha"]
    do = (dx1 @ P["Wo"].T) * P["alpha"]
    do = do.reshape(T, h, dh)
    dp = np.einsum("thd,shd->hts", do, cache["v2"])
    dv2 = np.einsum("hts,thd->shd", cache["p"], do)
    ds = cache["p"] * (dp - (dp * cache["p"]).sum(axis=-1, keepdims=True)) / np.sqrt(dh)
    dq_r = np.einsum("hts,shd->thd", ds, cache["k2"])
    dk2 = np.einsum("hts,thd->shd", ds, cache["q_r"])
    rep = h // g
    dk_r = dk2.reshape(T, g, rep, dh).sum(axis=2)
    dv = dv2.reshape(T, g, rep, dh).sum(axis=2)
    dq = _rope_bwd(dq_r, cache["cq"])
    dk = _rope_bwd(dk_r, cache["ck"])
    gr["Wq"] = cache["xn"].T @ dq.reshape(T, h * dh)
    gr["Wk"] = cache["xn"].T @ dk.reshape(T, g * dh)
    gr["Wv"] = cache["xn"].T @ dv.reshape(T, g * dh)
    dxn = (dq.reshape(T, h * dh) @ P["Wq"].T) + (dk.reshape(T, g * dh) @ P["Wk"].T) + (dv.reshape(T, g * dh) @ P["Wv"].T)
    # RMSNorm 1
    gr["n1"] = (dxn * cache["x"] / cache["r1"]).sum(axis=0)
    t1 = (P["n1"] * dxn * cache["x"]).sum(axis=-1, keepdims=True)
    dx = dx1 + P["n1"] * dxn / cache["r1"] - cache["x"] * t1 / (n * cache["r1"] ** 3)
    return dx, gr
