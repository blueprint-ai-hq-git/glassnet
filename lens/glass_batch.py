#!/usr/bin/env python3
"""glass_batch.py - the SAME block, but attention is per sequence instead of spanning the batch.

WHY THIS FILE EXISTS (2026-11-21 14:10)
A leak test (lens/diag_batch_leak.py) proved that glass_lm mixes sequences: it flattens a batch to (B*T, d) and calls forward_record,
which reads its input as ONE sequence of length T=B*T. The causal mask then spans the whole flattened batch, so sequence k can read
sequences 0..k-1.

    changing ONLY sequence 0's tokens moved sequence 0's logits by 1.183650e-01 ... and the LAST sequence's by 4.599481e-02.

That means the batch was never independent, the effective context was B*T (32 x 8 = 256 tokens in most probe runs) instead of T, and
batch size silently changed the model. Every probe run through glass_lm before this fix is provisional.

WHAT DOES NOT CHANGE: the mathematics of one sequence. This file is the batched re-derivation of the same block - same LayerNorm, same
multi-head causal attention, same residual MLP - with the head reshape carried through a batch axis. glass_grad.py is left untouched and
still certified for the single-sequence case, and the certification below proves this file agrees with it exactly at B=1.

CERTIFICATION (both run by `python3 lens/glass_batch.py`):
  1. B=1 equivalence: forward and every gradient must match glass_grad exactly (to machine precision).
  2. finite differences: with B=3, every named gradient is checked against numerical gradients in float64.
  3. isolation: changing one sequence must not move another sequence's output - exactly 0.0, which is the property glass_lm lacked.
"""
import numpy as np

from lens.glass_block import layernorm, split_heads, merge_heads
from lens.glass_grad import make_params, forward_record, backward_record


def ln_backward_nd(dout, x, scale, eps=1e-5):
    """LayerNorm backward for ANY number of leading batch dims.

    BUG FIXED (2026-11-21 14:20): the shared ln_backward in glass_grad sums the scale/shift gradients over axis 0 only. That is correct
    for input shaped (T, D) - the certified single-sequence case - but for (B, T, D) it returns scales of shape (T, D) instead of (D,).
    The batched backward silently produced the wrong shape, which the B=1 equivalence check caught as a 5.99 gradient difference while
    the forward pass matched to 0.000e+00. The parameter gradients must be summed over EVERY leading axis, because one scale is shared
    by the whole batch.
    """
    D = x.shape[-1]
    mu = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    sigma = np.sqrt(var + eps)
    xhat = (x - mu) / sigma
    dxhat = dout * scale
    axes = tuple(range(x.ndim - 1))
    dscale = (dout * xhat).sum(axis=axes)
    dshift = dout.sum(axis=axes)
    dx = (1.0 / (D * sigma)) * (D * dxhat - dxhat.sum(axis=-1, keepdims=True)
                                - xhat * (dxhat * xhat).sum(axis=-1, keepdims=True))
    return dx, dscale, dshift


def _causal_mask(T):
    return np.triu(np.ones((T, T), dtype=bool), k=1)


def forward_batch(x3, p, n_heads, norm=True):
    """x3: (B, T, D). Same computation as forward_record, but attention runs WITHIN each sequence."""
    B, T, D = x3.shape
    dh = D // n_heads
    rec = {"x": x3, "B": B, "T": T, "D": D, "dh": dh, "norm": norm}

    n1 = layernorm(x3, p["ln1_scale"], p["ln1_shift"]) if norm else x3
    q, k, v = n1 @ p["Wq"], n1 @ p["Wk"], n1 @ p["Wv"]                       # (B,T,D)
    qh = q.reshape(B, T, n_heads, dh).transpose(0, 2, 1, 3)                  # (B,H,T,dh)
    kh = k.reshape(B, T, n_heads, dh).transpose(0, 2, 1, 3)
    vh = v.reshape(B, T, n_heads, dh).transpose(0, 2, 1, 3)

    scores = np.einsum("bhtd,bhsd->bhts", qh, kh) / np.sqrt(dh)              # per-sequence: no b-b coupling anywhere
    mask = _causal_mask(T)
    s = np.where(mask[None, None, :, :], -np.inf, scores)
    s = s - s.max(axis=-1, keepdims=True)
    e = np.exp(s)
    weights = e / e.sum(axis=-1, keepdims=True)
    ctx = np.einsum("bhts,bhsd->bhtd", weights, vh)
    ctx_merged = ctx.transpose(0, 2, 1, 3).reshape(B, T, D)
    attn = ctx_merged @ p["Wo"]

    x1 = x3 + attn
    n2 = layernorm(x1, p["ln2_scale"], p["ln2_shift"]) if norm else x1
    a = n2 @ p["W1"]
    relu_a = np.maximum(a, 0.0)
    mlp = relu_a @ p["W2"]
    out = x1 + mlp

    rec.update({"n1": n1, "qh": qh, "kh": kh, "vh": vh, "weights": weights, "ctx": ctx,
                "ctx_merged": ctx_merged, "attn": attn, "x1": x1, "n2": n2, "a": a, "relu_a": relu_a})
    return out, rec


def backward_batch(dout, rec, p, n_heads):
    """Reverse of forward_batch. Returns (dx, grads) - grads are summed over the batch, exactly as a shared weight demands."""
    B, T, D, dh = rec["B"], rec["T"], rec["D"], rec["dh"]
    g = {}

    dx1 = dout.copy()
    dmlp = dout

    g["W2"] = np.einsum("btd,bte->de", rec["relu_a"], dmlp)
    drelu_a = dmlp @ p["W2"].T
    da = drelu_a * (rec["a"] > 0)

    g["W1"] = np.einsum("btd,bte->de", rec["n2"], da)
    dn2 = da @ p["W1"].T

    if rec["norm"]:
        dx1_ln, g["ln2_scale"], g["ln2_shift"] = ln_backward_nd(dn2, rec["x1"], p["ln2_scale"])
        dx1 = dx1 + dx1_ln
    else:
        g["ln2_scale"] = np.zeros_like(p["ln2_scale"])
        g["ln2_shift"] = np.zeros_like(p["ln2_shift"])
        dx1 = dx1 + dn2

    dx = dx1.copy()
    dattn = dx1

    g["Wo"] = np.einsum("btd,bte->de", rec["ctx_merged"], dattn)
    dctx_merged = dattn @ p["Wo"].T
    dctx = dctx_merged.reshape(B, T, n_heads, dh).transpose(0, 2, 1, 3)

    weights = rec["weights"]
    dw = np.einsum("bhtd,bhsd->bhts", dctx, rec["vh"])
    dvh = np.einsum("bhts,bhtd->bhsd", weights, dctx)

    ds = weights * (dw - (dw * weights).sum(axis=-1, keepdims=True))
    dqh = np.einsum("bhts,bhsd->bhtd", ds, rec["kh"]) / np.sqrt(dh)
    dkh = np.einsum("bhts,bhtd->bhsd", ds, rec["qh"]) / np.sqrt(dh)

    dq = dqh.transpose(0, 2, 1, 3).reshape(B, T, D)
    dk = dkh.transpose(0, 2, 1, 3).reshape(B, T, D)
    dv = dvh.transpose(0, 2, 1, 3).reshape(B, T, D)

    g["Wq"] = np.einsum("btd,bte->de", rec["n1"], dq)
    g["Wk"] = np.einsum("btd,bte->de", rec["n1"], dk)
    g["Wv"] = np.einsum("btd,bte->de", rec["n1"], dv)
    dn1 = dq @ p["Wq"].T + dk @ p["Wk"].T + dv @ p["Wv"].T

    if rec["norm"]:
        dx_ln, g["ln1_scale"], g["ln1_shift"] = ln_backward_nd(dn1, rec["x"], p["ln1_scale"])
        dx = dx + dx_ln
    else:
        g["ln1_scale"] = np.zeros_like(p["ln1_scale"])
        g["ln1_shift"] = np.zeros_like(p["ln1_shift"])
        dx = dx + dn1

    return dx, g


# -------------------------------------------------------------------------------------------------------------------------------
# certification
# -------------------------------------------------------------------------------------------------------------------------------

def _loss_of(x3, p, H, norm=True):
    out, rec = forward_batch(x3, p, H, norm=norm)
    return float((out ** 2).mean()), out, rec


def certify(verbose=True):
    rng = np.random.default_rng(0)
    D, H, T, B = 8, 2, 5, 3
    p = make_params(D, H, 2 * D, seed=3, dtype=np.float64)
    x3 = rng.standard_normal((B, T, D))

    worst = 0.0
    ok_all = True

    # ---- 1. B=1 equivalence with the certified single-sequence code ----
    x1 = x3[0]
    o1, r1 = forward_record(x1, p, H)
    ob, rb = forward_batch(x3[:1], p, H)
    fwd_eq = float(np.abs(o1 - ob[0]).max())
    dout1 = rng.standard_normal(o1.shape)
    dx1, g1 = backward_record(dout1, r1, p, H)
    dxb, gb = backward_batch(dout1[None, :, :], rb, p, H)
    grad_eq = max([float(np.abs(g1[k] - gb[k]).max()) for k in g1] + [float(np.abs(dx1 - dxb[0]).max())])
    if verbose:
        print("1. B=1 equivalence with the certified single-sequence code")
        print("   forward max abs difference      %.3e" % fwd_eq)
        print("   every gradient max abs diff     %.3e" % grad_eq)
    ok_all &= (fwd_eq < 1e-12 and grad_eq < 1e-12)

    # ---- 2. finite differences on the batched version ----
    out, rec = forward_batch(x3, p, H)
    dout = (2.0 / out.size) * out
    dx, g = backward_batch(dout, rec, p, H)

    eps = 1e-6
    if verbose:
        print("2. finite differences, B=%d (float64)" % B)
    for name in sorted(g):
        arr = p[name]
        flat = arr.reshape(-1)
        num = np.zeros_like(flat)
        for i in range(flat.size):
            orig = flat[i]
            flat[i] = orig + eps
            lp, _, _ = _loss_of(x3, p, H)
            flat[i] = orig - eps
            lm_, _, _ = _loss_of(x3, p, H)
            flat[i] = orig
            num[i] = (lp - lm_) / (2 * eps)
        an = g[name].reshape(-1)
        denom = np.maximum(np.abs(num) + np.abs(an), 1e-12)
        rel = float((np.abs(num - an) / denom).max())
        worst = max(worst, rel)
        ok_all &= (rel < 1e-5)
        if verbose:
            print("   %-12s worst relative %.3e   %s" % (name, rel, "ok" if rel < 1e-5 else "FAIL"))
    # input gradient
    flat = x3.reshape(-1)
    nmax = min(flat.size, 40)          # compute exactly as many numerical entries as are compared
    numx = np.zeros(nmax)
    for i in range(nmax):
        orig = flat[i]
        flat[i] = orig + eps
        lp, _, _ = _loss_of(x3, p, H)
        flat[i] = orig - eps
        lm_, _, _ = _loss_of(x3, p, H)
        flat[i] = orig
        numx[i] = (lp - lm_) / (2 * eps)
    an = dx.reshape(-1)[:nmax]
    denom = np.maximum(np.abs(numx) + np.abs(an), 1e-12)
    relx = float((np.abs(numx - an) / denom).max())
    worst = max(worst, relx)
    ok_all &= (relx < 1e-5)
    if verbose:
        print("   %-12s worst relative %.3e   %s" % ("dInput", relx, "ok" if relx < 1e-5 else "FAIL"))

    # ---- 3. isolation: the property glass_lm did not have ----
    a = rng.integers(0, 5, size=(4, 6))
    b = a.copy()
    b[0] = (b[0] + 2) % 5
    xa = np.eye(8)[a % 8].astype(np.float64)
    xb = np.eye(8)[b % 8].astype(np.float64)
    oa, _ = forward_batch(xa, p, H)
    ob2, _ = forward_batch(xb, p, H)
    leak = float(np.abs(oa[-1] - ob2[-1]).max())
    if verbose:
        print("3. isolation: changing sequence 0 moves the LAST sequence by %.3e  %s"
              % (leak, "(exactly isolated)" if leak == 0.0 else "(LEAK!)"))
    ok_all &= (leak == 0.0)

    if verbose:
        print("\nVERDICT: %s   worst gradient error %.3e" % ("PASS" if ok_all else "FAIL", worst))
    return ok_all, worst


if __name__ == "__main__":
    ok, w = certify(verbose=True)
    raise SystemExit(0 if ok else 1)
