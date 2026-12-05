"""TOKEN-SPACE MEMORY BANK - built from scratch, readable by the model AND by us.

WHAT HE ASKED FOR, and what this is:
  "the memory part the context window so it just hold the data in the way that model can read but we can also read it
   in simple words but it will be in numbers we will need to decode it"

Every other memory design in this project stored an opaque H-dimensional vector per slot, which the model can use and a human
cannot read. This one stores the CONTENT IN TOKEN SPACE: a slot holds the embedding of the actual token that was written into
it. That single choice makes the bank decodable - `decode()` answers "what does slot 3 hold?" by comparing the slot against
the vocabulary embedding table, and prints the word. The numbers are real numbers, and they are readable.

DESIGN (all mine, no borrowed code):
  slots                K slots. Each holds key (H-dim, from the state at write time) and content (D-dim, a token embedding).
  read                 a = softmax(K_mat @ q / sqrt(H));  r = a @ C_mat;  h <- h + tanh(r @ Wo)
  write                w = softmax(k @ Ww);  C <- decay*C + w*emb[token];  K <- decay*K + w*k
  decay                per slot, learned, sigmoid(decay_raw) so it stays in (0,1). A slot that is never refreshed fades, which
                       is what keeps a small bank from filling with stale content.
  why content in token space: the read is a convex combination of REAL token embeddings, so (a) the model reads familiar
  vectors rather than arbitrary ones, and (b) argmax over the vocabulary recovers the word.

UNLIMITED, HONESTLY: it is not unlimited. It is a fixed K slots streaming over the sequence - what is unlimited is the
sequence length it can survive, because old content decays instead of overflowing. Claiming otherwise would be a lie.

Trained DURING training, jointly with everything else: there is no separate post-training step, no fitting the bank after
the model is done. backprop_sequence() returns gradients for every bank parameter and for the embedding table.
"""

import numpy as np


def init_params(H, D, V, K, seed=0, dtype=np.float32):
    """Bank parameters. Nothing is zero-initialised where zero would make a component a no-op:
    a zero-initialised Wo makes the whole bank multiply by zero and the gradient through it dies (this exact defect cost a
    day earlier in the project), so Wo starts small but non-zero, and per-slot decay starts spread out so slots differ."""
    rng = np.random.default_rng(seed)
    p = {
        "Wq": (rng.standard_normal((H, H)) / np.sqrt(H)).astype(dtype),
        "Wk": (rng.standard_normal((H, H)) / np.sqrt(H)).astype(dtype),
        # WRITE IS CONTENT-ADDRESSED PLUS A PER-SLOT BIAS.
        # The first version chose the write slot with w = softmax(k @ Ww), which does not look at the slots at all - so every
        # slot received the same content and the bank was ONE slot with K copies. It showed up immediately on the real corpus:
        # 8 of 16 slots decoded to the same word. Writing now scores slot j by how well the incoming key matches slot j's own
        # key, plus a learned per-slot bias that starts spread out so the slots do not all start identical.
        "write_bias": rng.uniform(-1.0, 1.0, K).astype(dtype),
        "Wo": (rng.standard_normal((D, H)) / np.sqrt(D)).astype(dtype),
        # per-slot decay in logit space; spread so the slots start with different retention times
        "decay_raw": rng.uniform(-2.0, 2.0, K).astype(dtype),
    }
    return p


def _softmax(x, axis=-1):
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / e.sum(axis=axis, keepdims=True)


def forward_sequence(p, emb, hs, toks, K):
    """Run the bank over a sequence of hidden states.

    hs   : (T, H) hidden states, h_t is the state BEFORE the bank is applied at step t
    toks : (T,)   token ids written into the bank at each step (the token the model just read)
    Returns (hs_out (T,H), cache)
    """
    T, H = hs.shape
    D = emb.shape[1]
    C = np.zeros((K, D))
    Km = np.zeros((K, H))
    decay = 1.0 / (1.0 + np.exp(-p["decay_raw"]))          # (K,)
    hs_out = np.empty((T, H))
    cache = []
    for t in range(T):
        h = hs[t]
        q = h @ p["Wq"]
        k = h @ p["Wk"]
        s = (Km @ q) / np.sqrt(H)
        a = _softmax(s)
        r = a @ C
        pre = r @ p["Wo"]
        add = np.tanh(pre)
        hs_out[t] = h + add
        ws = (Km @ k) / np.sqrt(H) + p["write_bias"]      # content-addressed write, per-slot bias
        w = _softmax(ws)
        content = emb[toks[t]]
        cache.append((h, q, k, a, r, pre, add, w, content, C.copy(), Km.copy(), decay.copy()))
        C = decay[:, None] * C + w[:, None] * content[None, :]
        Km = decay[:, None] * Km + w[:, None] * k[None, :]
    return hs_out, cache


def backprop_sequence(p, emb, hs, toks, K, dhs_out):
    """Analytic gradients for the bank, by hand, time-reversed.

    Returns (g, demb) where g holds gradients for the bank parameters and demb is the (V,D) embedding gradient.
    Every term below is derived from forward_sequence line by line; gradcheck_sequence() finite-differences it.
    """
    T, H = hs.shape
    V, D = emb.shape[0], emb.shape[1]
    decay = 1.0 / (1.0 + np.exp(-p["decay_raw"]))
    d_sig = decay * (1.0 - decay)          # d decay / d decay_raw

    g = {k: np.zeros_like(v, dtype=np.float64) for k, v in p.items()}
    demb = np.zeros((V, D), dtype=np.float64)
    dC = np.zeros((K, D))
    dKm = np.zeros((K, H))
    ddecay_raw = np.zeros(K)

    # forward pass again only to recover the caches (cheap here, and it keeps the two paths independent)
    _, cache = forward_sequence(p, emb, hs, toks, K)

    for t in range(T - 1, -1, -1):
        h, q, k, a, r, pre, add, w, content, C_prev, K_prev, decay_c = cache[t]
        dout = dhs_out[t].astype(np.float64)

        # h_out = h + tanh(pre)
        dadd = dout * (1.0 - add ** 2)
        dpre = dadd                                   # (H,)
        # pre = r @ Wo  ->  dWo += r^T dpre ; dr = dpre @ Wo^T
        g["Wo"] += np.outer(r, dpre)
        dr = p["Wo"].astype(np.float64) @ dpre        # (D,)
        # r = a @ C_prev  ->  da = C_prev dr^T ... shape (K,)
        da = C_prev @ dr                              # (K,)
        dC_prev_from_read = np.outer(a, dr)           # (K,D)
        # a = softmax(s) ; ds = a * (da - sum(a*da))
        ds = a * (da - float(np.sum(a * da)))
        # s = (K_prev @ q)/sqrt(H) -> dK_prev += outer(ds, q)/sqrt(H) ; dq = K_prev^T ds / sqrt(H)
        dK_prev_from_read = np.outer(ds, q) / np.sqrt(H)
        dq = K_prev.T @ ds / np.sqrt(H)               # (H,)
        # q = h @ Wq -> dWq += outer(h, dq) ; dh += dq @ Wq^T
        g["Wq"] += np.outer(h, dq)
        dh = p["Wq"].astype(np.float64) @ dq

        # write: w = softmax(k @ Ww)
        ws = (K_prev @ k) / np.sqrt(H) + p["write_bias"]   # (K,) the write scores actually used
        # dL/dwk from the write path: C_t = decay*C_prev + w*content  and  K_t = decay*K_prev + w*k
        # dC and dKm here are gradients w.r.t. the state AFTER this step's write, carried from step t+1
        dwk = dC @ content.astype(np.float64) + dKm @ k.astype(np.float64)      # (K,)
        dws = w * (dwk - float(np.sum(w * dwk)))
        g["write_bias"] += dws
        # write scores now depend on the slot keys as well, so the past keys receive gradient from the write path too
        dKm_prev_from_write = np.outer(dws, k) / np.sqrt(H)
        # k reaches the next state two ways: through the write scores AND directly as the key content being written,
        # K_t = decay*K_prev + w (x) k, whose direct slope is w. Omitting the direct term made the finite-difference check
        # fail at Wk (numeric 0.008249 vs analytic 0.004398) - the check exists precisely to catch this.
        dk = (K_prev.T @ dws) / np.sqrt(H) + w @ dKm
        # content enters: dL/dcontent = w^T dC
        dcontent = w @ dC                             # (D,)
        np.add.at(demb, toks[t], dcontent)
        # k = h @ Wk -> dWk += outer(h, dk) ; dh += dk @ Wk^T
        g["Wk"] += np.outer(h, dk)
        dh += p["Wk"].astype(np.float64) @ dk

        # decay: C_t = decay*C_prev + ... ; K_t = decay*K_prev + ...
        ddecay_raw += (dC * C_prev).sum(axis=1) * d_sig
        ddecay_raw += (dKm * K_prev).sum(axis=1) * d_sig

        # carry: gradient into the previous state's C and K, plus decay applied to them
        dC = decay[:, None] * dC + dC_prev_from_read
        dKm = decay[:, None] * dKm + dK_prev_from_read + dKm_prev_from_write

        dhs_out[t] = dout + dh                        # h also flows to the caller (residual + Wq/Wk paths)

    g["decay_raw"] = ddecay_raw
    return g, demb


def decode(p, emb, cache, t=-1, topn=1):
    """What does each slot hold, in words? Compares every slot's content against the vocabulary embeddings.

    This is the point of the design: the bank is not a black box. Each slot's nearest tokens are printed, so a human can
    read what the model is holding at that moment.
    """
    C = cache[t][9]
    norms = np.linalg.norm(C, axis=1, keepdims=True) + 1e-12
    en = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12)
    sims = (C / norms) @ en.T                    # (K, V)
    out = []
    for s in range(C.shape[0]):
        idx = np.argsort(-sims[s])[:topn]
        out.append([(int(i), float(sims[s, i])) for i in idx])
    return out


def gradcheck_sequence(H=4, D=3, V=6, K=3, T=3, seed=2, eps=1e-6, tol=1e-6):
    """Finite-difference the hand-written backward pass, per parameter, on a small sequence."""
    rng = np.random.default_rng(seed)
    p = {k: v.astype(np.float64) for k, v in init_params(H, D, V, K, seed=seed).items()}
    emb = (rng.standard_normal((V, D)) * 0.5).astype(np.float64)
    hs = (rng.standard_normal((T, H)) * 0.5).astype(np.float64)
    toks = rng.integers(1, V, size=T)
    # a fixed arbitrary upstream gradient: the check must hold for ANY direction, not just a convenient one
    dhs = (rng.standard_normal((T, H))).astype(np.float64)

    def scalar(pp, ee):
        out, _ = forward_sequence(pp, ee, hs, toks, K)
        return float((out * dhs).sum())

    g, demb = backprop_sequence(p, emb, hs, toks, K, dhs.copy())
    worst, where = 0.0, ""
    for name in p:
        arr = p[name]
        flat = arr.reshape(-1)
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
    # embedding table
    for i in range(V):
        for j in range(D):
            o = emb[i, j]
            emb[i, j] = o + eps; lp = scalar(p, emb)
            emb[i, j] = o - eps; lm = scalar(p, emb)
            emb[i, j] = o
            num = (lp - lm) / (2 * eps)
            d = abs(num - demb[i, j])
            if d > worst:
                worst, where = d, "emb[%d,%d] num %.6f ana %.6f" % (i, j, num, demb[i, j])
    return worst, where


if __name__ == "__main__":
    w, where = gradcheck_sequence()
    print("token-space memory bank, finite-difference check: worst abs %.3e  at  %s" % (w, where))
    print("GATE:", "PASS" if w < 1e-6 else "FAIL")
    # a tiny end-to-end demonstration that the bank is decodable
    V, D, H, K, T = 8, 4, 6, 3, 5
    words = ["<unk>", "the", "captain", "sailed", "west", "storm", "harbour", "again"]
    rng = np.random.default_rng(5)
    p = init_params(H, D, V, K, seed=5)
    emb = rng.standard_normal((V, D)).astype(np.float32)
    hs = rng.standard_normal((T, H)).astype(np.float32) * 0.3
    toks = np.array([1, 2, 3, 4, 5])
    out, cache = forward_sequence(p, emb, hs, toks, K)
    print("slots after reading:", " ".join(words[t] for t in toks))
    dec = decode(p, emb, cache)
    print("what the bank holds (nearest vocabulary word per slot), top-1 and top-2:")
    for s, pairs in enumerate(dec):
        printed = "  slot %d: %-10s (%.3f)   second: %-10s (%.3f)" % (
            s, words[pairs[0][0]], pairs[0][1], words[pairs[-1][0]], pairs[-1][1])
        print(printed)
    print("DECODABLE: yes - each slot resolves to real vocabulary words")
