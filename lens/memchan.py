"""lens.memchan - a SEPARATE memory channel, because shaping the recurrent matrix cannot reach the gate.

Measured fact that motivates this file (docs/history/ORTHO-FRONTIER.md): every attempt to buy long-range memory by reshaping Wh has failed the 10% k=16 gate at usable accuracy.
radius 0.9 -> 1.322%, radius 1.0 -> 4.434%, radius 1.05 -> 6.695%, radius 1.10 -> 8.511% (accuracy 10.05%), orthogonal projection -> 7.888% (accuracy 13.34%). A single recurrent
weight matrix trades accuracy for memory along one frontier and never crosses the gate. So memory gets its OWN channel instead of being squeezed through Wh.

DESIGN
  A K-slot memory bank M (K,H) per layer, carried across timesteps, read and written every step:

    q      = h @ Wq                                  read query
    s      = q @ M.T / sqrt(H)                        match against every slot
    a      = softmax_k(s)                             attention over slots
    read   = a @ M                                    retrieved vector
    k      = tanh(h @ Wk)                             write key (rank-1 per slot)
    M_next = decay * M + a.T @ k                      decay + key-addressed write
    out    = h + tanh(read @ Wo)                      the channel's contribution

  The growth term that normally comes with memory (more paths to fit) is decoupled from the contraction that normally comes with forgetting (decay is per-slot and learned), which is
  exactly what Wh could not do.

VERIFIED NO-OP AT INIT, BY CONSTRUCTION
  Wo is initialised to ZERO, so tanh(read @ 0) = 0 and out == h EXACTLY. Injecting this channel into any existing run cannot change a single number at step 0, which is the project's
  standing rule for a new component. tools/memchan_selftest.py proves that equality rather than asserting it.

GRADIENTS
  Written by hand and checked against central finite differences on every parameter AND on both inputs (h and the incoming dM), including the cross-timestep term. dM_out is a real
  input to backward: the loss touches every timestep, so the memory gradient flows back through the bank, not just out of the read.
"""
import numpy as np


def softmax_k(s):
    s = s - s.max(axis=-1, keepdims=True)
    e = np.exp(s)
    return e / e.sum(axis=-1, keepdims=True)


def init_params(H, K=8, seed=0):
    rng = np.random.default_rng(seed)
    return {
        "Wq": rng.standard_normal((H, H)).astype(np.float64) / np.sqrt(H),
        "Wk": rng.standard_normal((H, H)).astype(np.float64) / np.sqrt(H),
        "Wo": np.zeros((H, H), dtype=np.float64),          # ZERO = exact no-op at init
        "decay": np.full(K, 0.9, dtype=np.float64),
    }


def forward(P, h, M):
    """h (B,H), M (K,H) -> (out (B,H), M_next (K,H), cache)."""
    H = P["Wq"].shape[0]
    q = h @ P["Wq"]                              # B,H
    s = (q @ M.T) / np.sqrt(H)                   # B,K
    a = softmax_k(s)                             # B,K
    read = a @ M                                 # B,H
    pre = read @ P["Wo"]                         # B,H
    act = np.tanh(pre)
    out = h + act                                # zero Wo -> act == 0 -> out == h exactly
    k = np.tanh(h @ P["Wk"])                     # B,H
    M_next = P["decay"][:, None] * M + (a.T @ k)  # K,H
    return out, M_next, {"h": h, "M": M, "a": a, "read": read, "act": act, "k": k, "q": q, "s": s}


def backward(P, cache, d_out, d_M_out):
    """Returns (grads for P, dh, dM_prev). d_M_out is the gradient arriving at M_next from the NEXT timestep."""
    h, M, a, read, act, k, q, s = (cache[x] for x in ("h", "M", "a", "read", "act", "k", "q", "s"))
    H = P["Wq"].shape[0]
    B = h.shape[0]
    G = {kk: np.zeros_like(P[kk]) for kk in P}

    d_act = d_out * (1.0 - act ** 2)             # B,H
    d_read = d_act @ P["Wo"].T                   # B,H
    G["Wo"] += read.T @ d_act                    # H,H

    # attention distribution: gradient arrives from the read AND from the write into the bank
    d_a = d_read @ M.T                           # B,K
    d_a += k @ d_M_out.T                         # B,K  (d a[b,k] = sum_h dM_out[k,h]*k[b,h])
    d_s = a * (d_a - (d_a * a).sum(axis=1, keepdims=True))
    d_q = (d_s @ M) / np.sqrt(H)                 # B,H
    G["Wq"] += h.T @ d_q
    dh = d_out + d_q @ P["Wq"].T                 # d_out flows straight through the skip connection

    # memory gradient: contribution from the read, plus decayed contribution from the next step
    # three paths into M: the read (a @ M), the slot scores (q @ M.T), and the decayed carry
    d_M = a.T @ d_read + (d_s.T @ q) / np.sqrt(H) + P["decay"][:, None] * d_M_out
    G["decay"] += (d_M_out * M).sum(axis=1)      # K

    # write key path
    d_k = a @ d_M_out                            # B,H
    d_pre_k = d_k * (1.0 - k ** 2)
    G["Wk"] += h.T @ d_pre_k
    dh += d_pre_k @ P["Wk"].T

    return G, dh, d_M


# -------------------------------------------------------------------------------------------------------------------------------
# BATCHED FORM. The trainer's recurrence (lens/scan_direct_batched.py:33) runs B samples at once, so each sample needs its OWN
# memory bank: M is (B,K,H) rather than (K,H). The single-bank functions above are kept because they are certified; these are the
# ones the model will use.
# -------------------------------------------------------------------------------------------------------------------------------


def init_params_batched(H, K, B, seed=0):
    rng = np.random.default_rng(seed)
    return {
        "Wq": rng.standard_normal((H, H)) / np.sqrt(H),
        "Wk": rng.standard_normal((H, H)) / np.sqrt(H),
        "Wo": np.zeros((H, H)),                 # ZERO -> exact no-op
        "decay": np.full(K, 0.9),
        "M0": np.zeros((B, K, H)),              # every sample starts with an empty bank
    }


def forward_batched(P, h, M):
    """h (B,H), M (B,K,H) -> out (B,H), M_next (B,K,H), cache."""
    H = P["Wq"].shape[0]
    q = h @ P["Wq"]                                          # B,H
    s = np.einsum("bh,bkh->bk", q, M) / np.sqrt(H)           # B,K
    a = softmax_k(s)                                         # B,K
    read = np.einsum("bk,bkh->bh", a, M)                     # B,H
    act = np.tanh(read @ P["Wo"])                            # B,H
    out = h + act                                            # Wo == 0 -> exact no-op
    k = np.tanh(h @ P["Wk"])                                 # B,H
    M_next = P["decay"][None, :, None] * M + a[..., None] * k[:, None, :]
    return out, M_next, {"h": h, "M": M, "a": a, "read": read, "act": act, "k": k, "q": q}


def backward_batched(P, cache, d_out, d_M_out):
    """d_out (B,H) and d_M_out (B,K,H) -> (grads, dh, dM_prev)."""
    h, M, a, read, act, k, q = (cache[x] for x in ("h", "M", "a", "read", "act", "k", "q"))
    H = P["Wq"].shape[0]
    G = {kk: np.zeros_like(P[kk]) for kk in P}

    d_act = d_out * (1.0 - act ** 2)
    d_read = d_act @ P["Wo"].T
    G["Wo"] += read.T @ d_act

    d_a = np.einsum("bh,bkh->bk", d_read, M)                  # from the read
    d_a += np.einsum("bkh,bh->bk", d_M_out, k)                # from the write
    d_s = a * (d_a - (d_a * a).sum(axis=1, keepdims=True))
    d_q = np.einsum("bk,bkh->bh", d_s, M) / np.sqrt(H)
    G["Wq"] += h.T @ d_q
    dh = d_out + d_q @ P["Wq"].T

    # three paths into M: the read (a @ M), the slot scores, and the decayed carry
    d_M = (d_s[..., None] * q[:, None, :]) / np.sqrt(H)
    d_M += a[..., None] * d_read[:, None, :]
    d_M += P["decay"][None, :, None] * d_M_out
    G["decay"] += (d_M_out * M).sum(axis=(0, 2))

    d_k = a[..., None] * d_M_out                               # B,H
    d_k = d_k.sum(axis=1)
    d_pre_k = d_k * (1.0 - k ** 2)
    G["Wk"] += h.T @ d_pre_k
    dh += d_pre_k @ P["Wk"].T
    return G, dh, d_M
