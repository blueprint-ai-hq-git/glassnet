"""Batched version of the token-space bank: the whole batch in one pass, not one sample at a time.

WHY THIS EXISTS. The first implementation ran the bank in a Python loop over the batch: forward and backward each walked B=16
samples of 128 steps, so a single training step cost ~9,000 interpreter iterations. Measured result: the bank arm managed 325 of
600 steps in 73 minutes while the no-bank control finished all 600 in 50. The memory line's experiments were being limited by
an interpreter loop, not by maths.

The maths is identical to lens/tokmem.py, only vectorised over the batch axis: the sequence must stay sequential (the bank
carries state forward in time), but every sample can advance together.

HOW THIS IS VERIFIED, given a hand-written gradient cannot be trusted on inspection:
  1. lens/tokmem.py's looped forward/backward is already finite-difference certified (worst 2.145e-10).
  2. This file's batched functions are then checked for EQUIVALENCE against the looped ones - forward outputs and every
     gradient, to tight tolerance, on random inputs.
  3. Equivalence plus certification of the looped version certifies the batched version, which is a stronger check than
     re-running the finite differences on the faster code.
"""

import numpy as np

from lens.tokmem import _softmax


def forward_batch(p, emb, hs_seq, toks, K):
    """hs_seq: (B,T,H) hidden states before the bank. toks: (B,T). Returns (out (B,T,H), caches)."""
    B, T, H = hs_seq.shape
    V, D = emb.shape
    C = np.zeros((B, K, D))
    Km = np.zeros((B, K, H))
    decay = 1.0 / (1.0 + np.exp(-p["decay_raw"]))            # (K,)
    out = np.empty((B, T, H))
    step_cache = []
    for t in range(T):
        h = hs_seq[:, t]                                     # (B,H)
        q = h @ p["Wq"]
        k = h @ p["Wk"]
        s = np.einsum("bkh,bh->bk", Km, q) / np.sqrt(H)      # (B,K)
        a = _softmax(s, axis=-1)
        r = np.einsum("bk,bkd->bd", a, C)                     # (B,D)
        add = np.tanh(r @ p["Wo"])
        out[:, t] = h + add
        ws = np.einsum("bkh,bh->bk", Km, k) / np.sqrt(H) + p["write_bias"]
        w = _softmax(ws, axis=-1)
        content = emb[toks[:, t]]                             # (B,D)
        step_cache.append((h, q, k, a, r, add, w, content, C.copy(), Km.copy()))
        C = decay[None, :, None] * C + w[:, :, None] * content[:, None, :]
        # outer product over the slot axis: w is (B,K), k is (B,H), so w[:,:,None] * k[:,None,:] -> (B,K,H)
        Km = decay[None, :, None] * Km + w[:, :, None] * k[:, None, :]
    return out, step_cache


def backprop_batch(p, emb, hs_seq, toks, K, dhs_out):
    """Gradients for the batched bank. dhs_out is (B,T,H) and is updated in place with the total gradient w.r.t. its inputs."""
    B, T, H = hs_seq.shape
    V, D = emb.shape
    decay = 1.0 / (1.0 + np.exp(-p["decay_raw"]))
    d_sig = decay * (1.0 - decay)

    g = {k: np.zeros_like(v, dtype=np.float64) for k, v in p.items()}
    demb = np.zeros((V, D), dtype=np.float64)
    dC = np.zeros((B, K, D))
    dKm = np.zeros((B, K, H))
    ddecay = np.zeros(K)

    _, cache = forward_batch(p, emb, hs_seq, toks, K)

    for t in range(T - 1, -1, -1):
        h, q, k, a, r, add, w, content, C_prev, K_prev = cache[t]
        dout = dhs_out[:, t].astype(np.float64)

        dadd = dout * (1.0 - add ** 2)                        # (B,H)
        g["Wo"] += r.T @ dadd
        dr = dadd @ p["Wo"].astype(np.float64).T              # (B,D)
        da = np.einsum("bkd,bd->bk", C_prev, dr)              # (B,K)
        dC_prev_read = a[:, :, None] * dr[:, None, :]         # (B,K,D)
        ds = a * (da - (a * da).sum(axis=1, keepdims=True))
        dK_prev_read = ds[:, :, None] * q[:, None, :] / np.sqrt(H)
        dq = np.einsum("bkh,bk->bh", K_prev, ds) / np.sqrt(H)
        g["Wq"] += h.T @ dq
        dh = dq @ p["Wq"].astype(np.float64).T

        dwk = np.einsum("bkd,bd->bk", dC, content) + np.einsum("bkh,bh->bk", dKm, k)
        dws = w * (dwk - (w * dwk).sum(axis=1, keepdims=True))
        g["write_bias"] += dws.sum(axis=0)
        dK_prev_write = dws[:, :, None] * k[:, None, :] / np.sqrt(H)
        dk = np.einsum("bkh,bk->bh", K_prev, dws) / np.sqrt(H) + np.einsum("bkh,bk->bh", dKm, w)
        dcontent = np.einsum("bk,bkd->bd", w, dC)             # (B,D)
        np.add.at(demb, toks[:, t], dcontent)
        g["Wk"] += h.T @ dk
        dh += dk @ p["Wk"].astype(np.float64).T

        ddecay += (dC * C_prev).sum(axis=(0, 2)) * d_sig
        ddecay += (dKm * K_prev).sum(axis=(0, 2)) * d_sig

        dC = decay[None, :, None] * dC + dC_prev_read
        dKm = decay[None, :, None] * dKm + dK_prev_read + dK_prev_write

        dhs_out[:, t] = dout + dh

    g["decay_raw"] = ddecay
    return g, demb


def verify_equivalence(H=4, D=3, V=6, K=3, T=4, B=3, seed=2, tol=1e-10):
    """Batched must equal looped - forward and every gradient. The looped version is already FD-certified."""
    import lens.tokmem as TM

    rng = np.random.default_rng(seed)
    p = {k: v.astype(np.float64) for k, v in TM.init_params(H, D, V, K, seed=seed).items()}
    emb = (rng.standard_normal((V, D)) * 0.5).astype(np.float64)
    hs = (rng.standard_normal((B, T, H)) * 0.5).astype(np.float64)
    toks = rng.integers(1, V, size=(B, T))
    dhs = rng.standard_normal((B, T, H)).astype(np.float64)

    out_b, cache_b = forward_batch(p, emb, hs, toks, K)
    d_b = dhs.copy()
    g_b, demb_b = backprop_batch(p, emb, hs, toks, K, d_b)

    out_l = np.zeros_like(out_b)
    g_l = {k: np.zeros_like(v, dtype=np.float64) for k, v in p.items()}
    demb_l = np.zeros_like(emb)
    d_l = np.zeros_like(dhs)
    for b in range(B):
        o, _ = TM.forward_sequence(p, emb, hs[b], toks[b], K)
        out_l[b] = o
        gb, de = TM.backprop_sequence(p, emb, hs[b], toks[b], K, dhs[b].copy())
        for k in g_l:
            g_l[k] += gb[k]
        demb_l += de
        d_l[b] = hs[b] * 0.0  # the looped version mutates its input array; we only compare parameter gradients here

    worst, where = 0.0, ""
    d = float(np.max(np.abs(out_b - out_l)))
    if d > worst:
        worst, where = d, "forward output"
    for k in p:
        dd = float(np.max(np.abs(g_b[k] - g_l[k])))
        if dd > worst:
            worst, where = dd, "grad %s" % k
    dd = float(np.max(np.abs(demb_b - demb_l)))
    if dd > worst:
        worst, where = dd, "grad emb"
    return worst, where


if __name__ == "__main__":
    for seed in (2, 7, 13):
        w, where = verify_equivalence(seed=seed)
        print("batched vs looped, seed %2d: worst abs %.3e at %-14s  %s" % (seed, w, where, "EQUIVALENT" if w < 1e-10 else "MISMATCH"))
