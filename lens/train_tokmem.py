"""Full model + token-space bank trained JOINTLY, from step 0.

He asked for the memory to be part of training, not bolted on afterwards: "make the each neural network for learning and
memorizing inside the model while it is training not after it is trained". This module is that - one training step that
backpropagates through the recurrent core AND through the token-space bank in the same pass, hand-written, no autograd
library.

MODEL (unchanged core, so any difference is attributable to the bank):
    h_t = tanh(emb[x_t] @ Wx + h_{t-1} @ Wh + b)                  recurrent core
    h'_t = h_t + bank(h_t, x_t)                                   token-space bank, residual
    logits = rms_norm(h'_t) * gain_ro @ Wa + ba + relu(emb[x_t] @ Wd) @ emb^T
TARGETS: next token, <unk> positions unweighted (unlearnable, as established in scan_direct_batched).

Backward is hand-derived for the whole path: readout -> bank -> recurrence -> embeddings. verify_tiny() finite-differences the
combined step, because a bank that trains on a wrong gradient is worse than no bank: it looks like it works.
"""

import numpy as np

import lens.tokmem as TM
import lens.tokmem_batch as TMB

# BATCHED: run the bank over the whole batch in one pass instead of a Python loop per sample. Measured motivation: the looped
# version managed 325 of 600 steps in 73 minutes. Equivalence to the looped (finite-difference certified) path: 2.2e-16.
BATCHED = True

# WHICH BANK, chosen by module flag: "tokmem" (the one that collapsed, kept for the record) or "window" (lens/winmem.py, the
# readable context window). The interfaces are identical - forward_batch(p, emb, hs, toks, K) and
# backprop_batch(p, emb, hs, toks, K, d_in) - so switching implementations is two call sites, not a rewrite, and the two cannot
# silently diverge in how the trainer uses them.
import lens.winmem as TMW
BANK_IMPL = "tokmem"


def init_model(V, D, H, seed=0, dtype=np.float32, tie=False):
    rng = np.random.default_rng(seed)
    if tie:
        # no Wa, no ba: the token embeddings are the answer table, so allocating one would be dead weight and a dead gradient
        return {
            "emb": (rng.standard_normal((V, D)) * 0.1).astype(dtype),
            "Wx": (rng.standard_normal((D, H)) / np.sqrt(D)).astype(dtype),
            "Wh": (rng.standard_normal((H, H)) / np.sqrt(H)).astype(dtype),
            "b": np.zeros(H, dtype=dtype),
            "Wd": (rng.standard_normal((D, D)) / np.sqrt(D)).astype(dtype),
            "gain_ro": np.ones(H, dtype=dtype),
            # Wp: the bottleneck from the H-dimensional state into the D-dimensional embedding space. The state is H and the
            # embeddings are D, so tying the answer table to the embeddings NEEDS this projection - and it is 256x128 = 32,768
            # parameters against the 3,072,512 the H x V table was costing. That is the whole trade.
            "Wp": (rng.standard_normal((H, D)) / np.sqrt(H)).astype(dtype),
        }
    return {
        "emb": (rng.standard_normal((V, D)) * 0.1).astype(dtype),
        "Wx": (rng.standard_normal((D, H)) / np.sqrt(D)).astype(dtype),
        "Wh": (rng.standard_normal((H, H)) / np.sqrt(H)).astype(dtype),
        "b": np.zeros(H, dtype=dtype),
        "Wa": (rng.standard_normal((H, V)) / np.sqrt(H)).astype(dtype),
        "ba": np.zeros(V, dtype=dtype),
        # Wd is D->D in the shipped model: pre = xs @ Wd is (B,T,D) and then multiplies emb.T (D,V). Matching the shipped shape
        # exactly matters, otherwise this trainer is not training the same architecture it claims to.
        "Wd": (rng.standard_normal((D, D)) / np.sqrt(D)).astype(dtype),
        "gain_ro": np.ones(H, dtype=dtype),
    }


def _softmax(x, axis=-1):
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / e.sum(axis=axis, keepdims=True)


def forward_backward(p, bank, chunks, pos, UNK, K, clip=1e9, want_grads=True, tie=False, pos_w=None, target_offset=1):
    """tie=True is FLAW 1's repair: logits come from the token embeddings themselves (h @ emb^T) instead of a separate
    H x V answer table. On the shipped shape that deletes 3,072,512 of 4,932,586 parameters - 62.3% of the model - and the
    freed budget is worth 46 recurrent layers. The maths is one line; the gradient is the only thing that needs care.

    Returns (loss, acc, (grads, bank_grads), None, raw_gradient_norm)."""
    B, L = chunks.shape
    T = L - 1
    V, D = p["emb"].shape
    H = p["Wh"].shape[0]
    emb = p["emb"].astype(np.float64)

    xs = emb[chunks[:, :-1]]                                  # (B,T,D)
    hs = np.zeros((B, T + 1, H))
    for t in range(T):
        hs[:, t + 1] = np.tanh(xs[:, t] @ p["Wx"] + hs[:, t] @ p["Wh"] + p["b"])

    # ---- bank over each sample's sequence (the bank keeps per-sample state, never shared across the batch)
    hs_out = hs.copy()
    bank_caches = []
    if K > 0:                                                 # K=0 is the no-bank control: the bank is skipped entirely
        if BATCHED:
            fwd = TMW.forward_batch if BANK_IMPL == "window" else TMB.forward_batch
            out, cache = fwd(bank, emb, hs[:, 1:], chunks[:, :-1], K)
            hs_out[:, 1:] = out
            bank_caches.append(cache)
        else:
            for b in range(B):
                seq_h = hs[b, 1:]                             # (T,H) state before the bank at each step
                out, cache = TM.forward_sequence(bank, emb, seq_h, chunks[b, :-1], K)
                hs_out[b, 1:] = out
                bank_caches.append(cache)

    pre_d = xs @ p["Wd"]
    dd = np.maximum(pre_d, 0.0)
    pos = np.asarray(pos)
    hsel = hs_out[:, pos + 1]
    dsel = dd[:, pos]
    s_h = np.sqrt(np.mean(hsel ** 2, axis=-1, keepdims=True) + 1e-8)
    u_h = hsel / s_h
    hin = u_h * p["gain_ro"]
    if tie:
        z = hin @ p["Wp"] + dsel            # (B,K,D): state projected into embedding space, plus the direct path
        lg = z @ emb.T
    else:
        lg = hin @ p["Wa"] + p["ba"] + dsel @ emb.T
    # TARGET OFFSET (2026-11-20 12:25). The target was always the NEXT token, which never needs the window: the model's
    # effective context is 2 tokens. With target_offset=N the target is N steps ahead, which cannot be read off the
    # immediately preceding token. The loss and its gradient are UNCHANGED (same cross-entropy, same dlogits) - only which
    # token is supervised changes, which is exactly the queue's "change WHAT is supervised per position" item.
    tg = chunks[:, target_offset:][:, pos].reshape(-1)
    n = len(tg)
    wts = (tg != UNK).astype(np.float64)
    # RANK WEIGHT (2026-11-19 20:45): the band analysis showed the model is a top-50 predictor - ranks 21-50 sit at 24.05% accuracy while ranks 50-100
    # are at 0.22% and 100-500 at exactly 0.00% across 1,100 positions. pos_w is an OPTIONAL per-position weight supplied by the driver (1.0 everywhere by
    # default, so nothing changes unless it is passed). It multiplies the existing <unk> mask BEFORE normalisation, and because the backward pass
    # multiplies dlogits by this same normalised wts, the gradient stays exactly consistent with the weighted loss - checked by finite differences.
    if pos_w is not None:
        wts = wts * np.asarray(pos_w, dtype=np.float64).reshape(-1)
    wts = wts / max(wts.sum(), 1.0)
    lg2 = lg.reshape(-1, V).copy()
    lg2[:, UNK] = -1e9
    pr = _softmax(lg2, axis=1)
    loss = float(-(wts * np.log(pr[np.arange(n), tg] + 1e-12)).sum())
    acc = float(((pr.argmax(axis=1) == tg) & (wts > 0)).sum() / max((wts > 0).sum(), 1))
    if not want_grads:
        return loss, acc, None, None, 0.0

    dlg = pr.copy()
    dlg[np.arange(n), tg] -= 1.0
    dlg *= wts[:, None]
    dlgB = dlg.reshape(B, -1, V)

    g = {k: np.zeros_like(v, dtype=np.float64) for k, v in p.items()}
    if tie:
        # logits = (hin + dsel) @ emb^T, so emb receives BOTH paths and the upstream gradient splits back into them
        g["emb"] += np.einsum("bkv,bkd->vd", dlgB, z.astype(np.float64), optimize=True)
        dz = np.einsum("bkv,vd->bkd", dlgB, emb, optimize=True)      # (B,K,D)
        g["Wp"] += hin.reshape(-1, H).T @ dz.reshape(-1, D)
        dhin = dz @ p["Wp"].astype(np.float64).T                      # (B,K,H)
        dp = dz
    else:
        g["Wa"] += hin.reshape(-1, H).T @ dlg
        g["ba"] += dlg.sum(axis=0)
        g["emb"] += np.einsum("bkv,bkd->vd", dlgB, dsel.astype(np.float64), optimize=True)
        dp = np.einsum("bkv,vd->bkd", dlgB, emb, optimize=True)
    dpre = np.zeros((B, T, D))
    dpre[:, pos] = dp * (pre_d[:, pos] > 0)
    g["Wd"] += xs.reshape(-1, D).T @ dpre.reshape(-1, D)
    dxs = np.einsum("bte,de->btd", dpre, p["Wd"].astype(np.float64), optimize=True)

    # readout-normalisation gradient
    if not tie:
        dhin = np.einsum("bkv,hv->bkh", dlgB, p["Wa"].astype(np.float64), optimize=True)
    dhin2 = dhin.reshape(-1, H)
    u2 = u_h.reshape(-1, H)
    g["gain_ro"] += np.sum(dhin2 * u2, axis=0)
    du2 = dhin2 * p["gain_ro"]
    dh_sel = (du2 - np.mean(du2 * u2, axis=1, keepdims=True) * u2) / s_h.reshape(-1, 1)
    dhs_out = np.zeros((B, T + 1, H))
    dhs_out[:, pos + 1] += dh_sel.reshape(B, -1, H)

    # ---- bank backward, per sample, then hand the total gradient back to the recurrence
    gbank = {k: np.zeros_like(v, dtype=np.float64) for k, v in bank.items()}
    # backprop_sequence writes the TOTAL gradient w.r.t. its input states back into the array it is given, so pass a copy and
    # read it back. Dropping that array (the first version did) throws away the bank's gradient into the recurrence, which
    # would train the bank and the core against each other - the finite-difference gate catches exactly this.
    dh_total = dhs_out.copy()
    if K > 0 and BATCHED:
        # whole batch in one pass; equivalence to the looped, FD-certified path checked to 2.2e-16 (lens/tokmem_batch.py)
        d_in = dhs_out[:, 1:].copy()
        bwd = TMW.backprop_batch if BANK_IMPL == "window" else TMB.backprop_batch
        gb, demb_all = bwd(bank, emb, hs[:, 1:], chunks[:, :-1], K, d_in)
        for k in gbank:
            gbank[k] += gb[k]
        g["emb"] += demb_all
        dh_total[:, 1:] = d_in
    for b in (range(B) if (K > 0 and not BATCHED) else range(0)):
        d_in = dhs_out[b, 1:].copy()
        gb, demb_b = TM.backprop_sequence(bank, emb, hs[b, 1:], chunks[b, :-1], K, d_in)
        for k in gbank:
            gbank[k] += gb[k]
        # backprop_sequence already scatters into a full (V,D) table, so this is a plain add, not np.add.at
        g["emb"] += demb_b
        dh_total[b, 1:] = d_in

    # ---- recurrence backward
    dh = np.zeros((B, T + 1, H))
    dh += dh_total
    for t in range(T - 1, -1, -1):
        da = dh[:, t + 1] * (1.0 - hs[:, t + 1] ** 2)
        g["b"] += da.sum(axis=0)
        g["Wx"] += xs[:, t].T @ da
        g["Wh"] += hs[:, t].T @ da
        dxs[:, t] += da @ p["Wx"].T
        if t > 0:
            dh[:, t] += da @ p["Wh"].T
    for b in range(B):
        np.add.at(g["emb"], chunks[b, :-1], dxs[b])

    gnorm = float(np.sqrt(sum((v ** 2).sum() for v in g.values()) + sum((v ** 2).sum() for v in gbank.values())))
    return loss, acc, (g, gbank), None, gnorm


def apply_update(p, bank, g, gbank, lr, clip):
    allg = list(g.values()) + list(gbank.values())
    norm = float(np.sqrt(sum((v ** 2).sum() for v in allg)))
    s = min(1.0, clip / (norm + 1e-12))
    for k in p:
        p[k] = (p[k] - lr * s * g[k]).astype(np.float32)
    for k in bank:
        bank[k] = (bank[k] - lr * s * gbank[k]).astype(np.float32)
    return norm


def verify_tiny(V=7, D=3, H=4, K=2, L=4, B=2, seed=3, eps=1e-6, tie=False):
    """Finite-difference the COMBINED step (model + bank). The module gate is not enough: the joint path is what trains."""
    rng = np.random.default_rng(seed)
    p = {k: v.astype(np.float64) for k, v in init_model(V, D, H, seed=seed, tie=tie).items()}
    bank = {k: v.astype(np.float64) for k, v in TM.init_params(H, D, V, K, seed=seed).items()}
    chunks = rng.integers(1, V, size=(B, L + 1))
    pos = np.arange(L - 2, L)
    UNK = 0

    def loss_of(pp, bb):
        l, a, _, _, _ = forward_backward(pp, bb, chunks, pos, UNK, K, want_grads=False, tie=tie)
        return l

    l0, a0, (g, gbank), _, _ = forward_backward(p, bank, chunks, pos, UNK, K, tie=tie)
    worst, where = 0.0, ""
    for src, gsrc, tag in ((p, g, "model"), (bank, gbank, "bank")):
        for name in src:
            flat = src[name].reshape(-1)
            for ix in range(flat.size):
                o = flat[ix]
                flat[ix] = o + eps
                lp = loss_of(p, bank)
                flat[ix] = o - eps
                lm = loss_of(p, bank)
                flat[ix] = o
                num = (lp - lm) / (2 * eps)
                ana = gsrc[name].reshape(-1)[ix]
                d = abs(num - ana)
                if d > worst:
                    worst, where = d, "%s.%s[%d] num %.6f ana %.6f" % (tag, name, ix, num, ana)
    return l0, worst, where


if __name__ == "__main__":
    for tie in (False, True):
        l0, w, where = verify_tiny(tie=tie)
        tag = "TIED READOUT (no Wa/ba)" if tie else "separate answer table"
        print("%-24s loss %.6f  worst abs %.3e  at %s  GATE: %s"
              % (tag, l0, w, where, "PASS" if w < 1e-6 else "FAIL"))
    # parameter count, measured, for the trade the audit identified
    V2, D2, H2 = 12002, 128, 256
    for tie in (False, True):
        pp = init_model(V2, D2, H2, seed=0, tie=tie)
        n = sum(v.size for v in pp.values())
        print("params %-22s %s" % ("tied" if tie else "untied", format(n, ",")))
