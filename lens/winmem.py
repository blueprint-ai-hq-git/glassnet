"""READABLE CONTEXT WINDOW - the memory he asked for, and the one the measurements say is buildable.

HIS SPEC, in his words: "the memory part the conlaxt window so it just hold the data in the way that model can read but we can
also read it in simple words but it will be in numbers we will need to decod it but it is readable for model and us".

WHAT WENT WRONG WITH THE FIRST TWO ATTEMPTS, measured, not guessed:
  1. OPACITY: slots held H-dimensional vectors. Unreadable by construction.
  2. SOFT WRITE: even after moving content into token space, the write was `w = softmax(scores)` over slots, so every token was
     written a little into EVERY slot. Measured on a trained bank: slot-to-slot cosine mean 0.864, max 1.000, "effective distinct
     slots 1.3 of 16", each slot 0.934 cosine to the mean slot direction. Sixteen slots, one slot's worth of information, and all
     sixteen decoded to the same word. The bank added +0.06 points of held-out accuracy.

THE DESIGN HERE IS DIFFERENT IN KIND, not tuned: the bank IS a window of the last K tokens. Slot j holds the embedding of exactly
one real token, and when it is replaced it is replaced WHOLLY - no blending. That makes three things true at once:
  - the model reads real token vectors, never an average of them;
  - a human can read the window directly: slot j is a word, not a direction;
  - the addressing is discrete (a ring buffer), so it needs no write policy to learn and cannot collapse.

READ is learned: q = h @ Wq, scores over the K keys (the states at which each token was written), attention, readout through Wo.
So the model chooses WHICH past tokens matter; what it cannot do is smear them together in storage.

GRADIENTS: the ring-buffer replacement is discrete and therefore contributes zero slope, so the analytic gradient is exact except at
replacement ties and finite differences confirm it.
"""

import numpy as np


def init_params(H, D, K, seed=0, dtype=np.float32, key_dim=None):
    rng = np.random.default_rng(seed)
    return {
        "Wq": (rng.standard_normal((H, H)) / np.sqrt(H)).astype(dtype),
        "Wk": (rng.standard_normal((H, H)) / np.sqrt(H)).astype(dtype),
        "Wo": (rng.standard_normal((D, H)) / np.sqrt(D)).astype(dtype),
    }


def forward_sequence(p, emb, hs, toks, K):
    """hs: (T,H) states before the window at each step. toks: (T,) the token read at that step.

    The window at step t contains the last min(K, t) tokens' contents and the keys of the states that wrote them.
    Returns (out (T,H), cache) where cache[t] holds what a human needs to read the window at step t.
    """
    T, H = hs.shape
    D = emb.shape[1]
    C = np.zeros((K, D))          # contents: real token embeddings, or zero if the slot is empty
    Km = np.zeros((K, H))         # keys: the state at write time
    filled = np.zeros(K, dtype=bool)
    out = np.empty((T, H))
    cache = []
    for t in range(T):
        h = hs[t]
        q = h @ p["Wq"]
        k = h @ p["Wk"]
        s = np.where(filled, (Km @ q) / np.sqrt(H), -1e9)      # empty slots cannot be read
        if np.any(filled):
            a = _softmax(s)
        else:
            a = np.zeros(K)
        r = a @ C
        pre = r @ p["Wo"]
        add = np.tanh(pre)
        out[t] = h + add
        cache.append((q, k, a, r, add, C.copy(), Km.copy(), filled.copy(), toks[t]))
        # RING BUFFER: replace slot t % K WHOLLY. No blending, which is the whole point.
        j = t % K
        C[j] = emb[toks[t]]
        Km[j] = k
        filled[j] = True
    return out, cache


def forward_batch(p, emb, hs_seq, toks, K):
    """Batched window bank. hs_seq (B,T,H), toks (B,T). The ring index t % K is the SAME for every sample, so batching is exact."""
    B, T, H = hs_seq.shape
    V, D = emb.shape
    C = np.zeros((B, K, D))
    Km = np.zeros((B, K, H))
    filled = np.zeros((B, K), dtype=bool)
    out = np.empty((B, T, H))
    cache = []
    for t in range(T):
        h = hs_seq[:, t]
        q = h @ p["Wq"]
        k = h @ p["Wk"]
        # AGE KEY (opt-in, 2026-11-19): without it the read has NO position or age information, so the only way to select a
        # slot is content similarity and a full window reads as a blend that lands on a wrong token 95% of the time (measured
        # on a real embedding matrix: K=16 nearest-token-is-one-of-the-16 = 5.0%). Slot j at step t holds data written at step
        # t - age, so age = (t - j) mod K is exactly the age of that slot's content, identical for every sample in the batch.
        if "age_emb" in p:
            age = (t - np.arange(K)) % K
            s = np.einsum("bkh,bh->bk", Km + p["age_emb"][age], q) / np.sqrt(H)
        else:
            age = None
            s = np.einsum("bkh,bh->bk", Km, q) / np.sqrt(H)
        s = np.where(filled, s, -1e9)
        a = _softmax(s, axis=-1)
        a = np.where(filled.any(axis=1, keepdims=True), a, 0.0)
        r = np.einsum("bk,bkd->bd", a, C)
        add = np.tanh(r @ p["Wo"])
        out[:, t] = h + add
        cache.append((q, k, a, r, add, C.copy(), Km.copy(), filled.copy(), age))
        j = t % K
        C[:, j] = emb[toks[:, t]]
        Km[:, j] = k
        filled[:, j] = True
    return out, cache


def backprop_batch(p, emb, hs_seq, toks, K, dhs_out):
    """Exact gradients for the batched window bank; dhs_out is updated in place with the total input gradient."""
    B, T, H = hs_seq.shape
    V, D = emb.shape
    g = {k: np.zeros_like(v, dtype=np.float64) for k, v in p.items()}
    demb = np.zeros((V, D), dtype=np.float64)
    dC_next = np.zeros((B, K, D))
    dKm_next = np.zeros((B, K, H))
    _, cache = forward_batch(p, emb, hs_seq, toks, K)

    for t in range(T - 1, -1, -1):
        q, k, a, r, add, C_prev, Km_prev, filled, age = cache[t]
        dout = dhs_out[:, t].astype(np.float64)
        dadd = dout * (1.0 - add ** 2)
        g["Wo"] += r.T @ dadd
        dr = dadd @ p["Wo"].astype(np.float64).T
        da = np.einsum("bkd,bd->bk", C_prev, dr)
        dC_read = a[:, :, None] * dr[:, None, :]
        ds = a * (da - (a * da).sum(axis=1, keepdims=True))
        ds = np.where(filled, ds, 0.0)
        dKm_read = ds[:, :, None] * q[:, None, :] / np.sqrt(H)
        dC_prev = dC_next + dC_read
        dKm_prev = dKm_next + dKm_read
        if age is not None:
            # d/dE[age_k] = sum_b ds_bk * q_b / sqrt(H); the same ds also flows through dq below
            np.add.at(g["age_emb"], age, (ds[:, :, None] * q[:, None, :] / np.sqrt(H)).sum(axis=0))
            dq = np.einsum("bkh,bk->bh", Km_prev + p["age_emb"][age], ds) / np.sqrt(H)
        else:
            dq = np.einsum("bkh,bk->bh", Km_prev, ds) / np.sqrt(H)
        g["Wq"] += hs_seq[:, t].T @ dq
        dh = dq @ p["Wq"].astype(np.float64).T
        j = t % K
        np.add.at(demb, toks[:, t], dC_next[:, j])
        dk = dKm_next[:, j].copy()
        g["Wk"] += hs_seq[:, t].T @ dk
        dh += dk @ p["Wk"].astype(np.float64).T
        # the pre-write slot keeps only this step's read contribution (same correction as the sequential path)
        dC_prev[:, j] = dC_read[:, j]
        dKm_prev[:, j] = dKm_read[:, j]
        dC_next = dC_prev
        dKm_next = dKm_prev
        dhs_out[:, t] = dout + dh
    return g, demb


def verify_batch_equivalence(H=5, D=3, V=7, K=3, T=6, B=4, seed=5, tol=1e-10):
    """Batched must equal the sequential, finite-difference-certified path."""
    rng = np.random.default_rng(seed)
    p = {k: v.astype(np.float64) for k, v in init_params(H, D, K, seed=seed).items()}
    emb = (rng.standard_normal((V, D)) * 0.5).astype(np.float64)
    hs = (rng.standard_normal((B, T, H)) * 0.5).astype(np.float64)
    toks = rng.integers(1, V, size=(B, T))
    dhs = rng.standard_normal((B, T, H)).astype(np.float64)

    out_b, _ = forward_batch(p, emb, hs, toks, K)
    d_b = dhs.copy()
    g_b, demb_b = backprop_batch(p, emb, hs, toks, K, d_b)

    out_l = np.zeros_like(out_b)
    g_l = {k: np.zeros_like(v, dtype=np.float64) for k, v in p.items()}
    demb_l = np.zeros_like(emb)
    for b in range(B):
        o, _ = forward_sequence(p, emb, hs[b], toks[b], K)
        out_l[b] = o
        gb, de = backprop_sequence(p, emb, hs[b], toks[b], K, dhs[b].copy())
        for k in g_l:
            g_l[k] += gb[k]
        demb_l += de
    worst, where = float(np.max(np.abs(out_b - out_l))), "forward"
    for k in p:
        d = float(np.max(np.abs(g_b[k] - g_l[k])))
        if d > worst:
            worst, where = d, "grad %s" % k
    d = float(np.max(np.abs(demb_b - demb_l)))
    if d > worst:
        worst, where = d, "grad emb"
    return worst, where


def _softmax(x, axis=-1):
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / e.sum(axis=axis, keepdims=True)


def backprop_sequence(p, emb, hs, toks, K, dhs_out):
    """Hand-derived gradients for the window bank. dhs_out (T,H) is updated in place with the total input gradient."""
    T, H = hs.shape
    V, D = emb.shape
    g = {k: np.zeros_like(v, dtype=np.float64) for k, v in p.items()}
    demb = np.zeros((V, D), dtype=np.float64)

    _, cache = forward_sequence(p, emb, hs, toks, K)

    # the window state is rebuilt going forward, so the backward pass keeps its own copy of the states BEFORE each write
    # gradient w.r.t. slot contents arrives from later reads only; the write itself is discrete, so it adds nothing
    dC_next = np.zeros((K, D))
    dKm_next = np.zeros((K, H))

    for t in range(T - 1, -1, -1):
        q, k, a, r, add, C_prev, Km_prev, filled, tok = cache[t]
        dout = dhs_out[t].astype(np.float64)
        dadd = dout * (1.0 - add ** 2)
        g["Wo"] += np.outer(r, dadd)
        dr = p["Wo"].astype(np.float64) @ dadd

        # read path: r = a @ C_prev
        da = C_prev @ dr
        dC_read = np.outer(a, dr)                        # gradient into the contents AS THEY WERE for this read
        ds = a * (da - float(np.sum(a * da)))
        ds = np.where(filled, ds, 0.0)
        dKm_read = np.outer(ds, q) / np.sqrt(H)
        dC_prev = dC_next + dC_read
        dKm_prev = dKm_next + dKm_read
        dq = Km_prev.T @ ds / np.sqrt(H)
        g["Wq"] += np.outer(np.asarray(hs[t]), dq)
        dh = p["Wq"].astype(np.float64) @ dq

        # ---- THE SLOT WRITTEN AT THIS STEP.
        # Slot j receives emb[toks[t]] and the key k at time t, and both SURVIVE until they are overwritten at t+K. So the
        # gradient they carry is exactly the accumulated gradient of that slot, and it must be attributed to THIS step's token
        # embedding and key before the slot is cleared. Omitting this dropped the embedding gradient entirely: the finite
        # difference read 1.423356 on emb[3,0] against an analytic 0.0, which is the check doing its job.
        # The ring buffer ALWAYS writes slot t % K - it does not matter whether the slot was empty or held something, the
        # content and key it now carries are this step's. Gating this on `filled[j]` (the state BEFORE the write) skipped the
        # attribution for the first K steps and left the embedding gradient wrong by 1.40.
        j = t % K
        demb[toks[t]] += dC_next[j]              # the content written here is emb[toks[t]]
        dk = dKm_next[j].copy()                  # the key written here is k = h @ Wk
        g["Wk"] += np.outer(hs[t], dk)
        dh += p["Wk"].astype(np.float64) @ dk

        # Slot j in the PRE-write state held the content from step t-K, and THIS step's read touched it. So in the pre-write
        # gradient that slot keeps only the read contribution - not the later writes' gradient (that belongs to emb[toks[t]],
        # attributed above) and not zero (zeroing it dropped the read's gradient into the old content and left the check off by
        # 0.63). Both mistakes were caught by the same finite-difference check.
        dC_prev[j] = dC_read[j]
        dKm_prev[j] = dKm_read[j]
        dC_next = dC_prev
        dKm_next = dKm_prev

        dhs_out[t] = dout + dh
    return g, demb


def decode(cache, t=-1, K=8):
    """The window in words: which tokens are in it. This is the deliverable, not a diagnostic."""
    _, _, _, _, _, C, _, filled, _ = cache[t]
    return C, filled


def verify_fd(H=4, D=3, V=6, K=3, T=5, seed=2, eps=1e-6):
    """Finite differences on the whole window-bank step: read path, key path, readout."""
    import numpy as np
    rng = np.random.default_rng(seed)
    p = {k: v.astype(np.float64) for k, v in init_params(H, D, K, seed=seed).items()}
    emb = (rng.standard_normal((V, D)) * 0.5).astype(np.float64)
    hs = (rng.standard_normal((T, H)) * 0.5).astype(np.float64)
    toks = rng.integers(1, V, size=T)
    dhs = rng.standard_normal((T, H)).astype(np.float64)

    def scalar(pp, ee):
        out, _ = forward_sequence(pp, ee, hs, toks, K)
        return float((out * dhs).sum())

    d_in = dhs.copy()
    g, demb = backprop_sequence(p, emb, hs, toks, K, d_in)
    worst, where = 0.0, ""
    for name in p:
        flat = p[name].reshape(-1)
        for ix in range(flat.size):
            o = flat[ix]
            flat[ix] = o + eps
            lp = scalar(p, emb)
            flat[ix] = o - eps
            lm = scalar(p, emb)
            flat[ix] = o
            num = (lp - lm) / (2 * eps)
            ana = g[name].reshape(-1)[ix]
            d = abs(num - ana)
            if d > worst:
                worst, where = d, "%s[%d] num %.6f ana %.6f" % (name, ix, num, ana)
    for i in range(V):
        for jx in range(D):
            o = emb[i, jx]
            emb[i, jx] = o + eps; lp = scalar(p, emb)
            emb[i, jx] = o - eps; lm = scalar(p, emb)
            emb[i, jx] = o
            num = (lp - lm) / (2 * eps)
            d = abs(num - demb[i, jx])
            if d > worst:
                worst, where = d, "emb[%d,%d] num %.6f ana %.6f" % (i, jx, num, demb[i, jx])
    return worst, where


if __name__ == "__main__":
    print("READABLE WINDOW BANK - 'management' problem test")
    V, D, H, K, T = 8, 4, 6, 4, 9
    words = ["<unk>", "the", "captain", "sailed", "west", "storm", "harbour", "again"]
    rng = np.random.default_rng(3)
    p = init_params(H, D, K, seed=3)
    emb = rng.standard_normal((V, D)).astype(np.float32)
    hs = rng.standard_normal((T, H)).astype(np.float32) * 0.3
    toks = np.array([1, 2, 3, 4, 5, 6, 7, 3, 2])   # length must equal T
    out, cache = forward_sequence(p, emb, hs, toks, K)
    C, filled = decode(cache, -1, K)
    print("  tokens fed:      ", " ".join(words[t] for t in toks))
    print("  window contents: ", " | ".join(words[int(np.argmin(((emb - C[s]) ** 2).sum(axis=1)))] if filled[s] else "(empty)" for s in range(K)))
    slot_sim = []
    for a in range(K):
        for b in range(a + 1, K):
            if filled[a] and filled[b] and np.linalg.norm(C[a]) > 0 and np.linalg.norm(C[b]) > 0:
                slot_sim.append(float(C[a] @ C[b] / (np.linalg.norm(C[a]) * np.linalg.norm(C[b]))))
    print("  slot-to-slot cosine (was 0.864 mean with soft writes): mean %.3f" % (np.mean(slot_sim) if slot_sim else float("nan")))
    w, where = verify_fd()
    print("  finite-difference: worst abs %.3e at %s  GATE: %s" % (w, where, "PASS" if w < 1e-6 else "FAIL"))
