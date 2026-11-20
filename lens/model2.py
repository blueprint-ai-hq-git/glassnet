"""TWO-LAYER RECURRENT CORE WITH A PER-LAYER READOUT - depth plus the transparency it buys.

WHY (FLAW 2, measured): the shipped model has ONE tanh recurrence, so any computation needing two sequential steps has to fit
inside a single state update. Its effective context is 2 tokens (9.27% at L=1, 16.73% at L=2, flat to L=128). And the parameter
audit showed the core was 1.3% of the model. Depth is where composition lives.

WHAT IS DIFFERENT FROM A STANDARD STACKED RNN, and why it matters for him:
  layer 1  h1_t = tanh(x_t @ Wx1 + h1_{t-1} @ Wh1 + b1)
  layer 2  h2_t = tanh(h1_t @ Wx2 + h2_{t-1} @ Wh2 + b2)
  bank     applied to layer 2 only, so there is ONE memory to read and decode (keeping it readable)
  readout  the ANSWER comes from layer 2, but layer 1 gets its OWN small readout trained on the same next-token objective.

That second readout is the transparency prize: every layer must predict the next token from its own state, so each layer has a
statement you can read and test on its own. It is also deep supervision, which is why it should help learning rather than just
decorate it. The per-layer readout is deliberately small (H -> D bottleneck into the shared embedding table) so it cannot quietly
become a second answer table.

Gradient: hand-written for both recurrences plus both readouts, and verified by finite differences on the whole combined step.
"""

import numpy as np

import lens.tokmem as TM
import lens.tokmem_batch as TMB


def init_model2(V, D, H, seed=0, dtype=np.float32, tie=True):
    rng = np.random.default_rng(seed)
    p = {
        "emb": (rng.standard_normal((V, D)) * 0.1).astype(dtype),
        "Wx1": (rng.standard_normal((D, H)) / np.sqrt(D)).astype(dtype),
        "Wh1": (rng.standard_normal((H, H)) / np.sqrt(H)).astype(dtype),
        "b1": np.zeros(H, dtype=dtype),
        "Wx2": (rng.standard_normal((H, H)) / np.sqrt(H)).astype(dtype),
        "Wh2": (rng.standard_normal((H, H)) / np.sqrt(H)).astype(dtype),
        "b2": np.zeros(H, dtype=dtype),
        "Wd": (rng.standard_normal((D, D)) / np.sqrt(D)).astype(dtype),
        "gain_ro": np.ones(H, dtype=dtype),
        # answer path (tied): state H -> embedding space D -> the shared embedding table
        "Wp": (rng.standard_normal((H, D)) / np.sqrt(H)).astype(dtype),
        # PER-LAYER readout for layer 1: a small H -> D bottleneck into the SAME embedding table, so it is not a second answer table
        "Wp1": (rng.standard_normal((H, D)) / np.sqrt(H)).astype(dtype),
    }
    return p


def _softmax(x, axis=-1):
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / e.sum(axis=axis, keepdims=True)


# The per-layer accuracy of layer 1, exposed as a module value so the transparency deliverable can be reported WITHOUT changing the
# return signature that verify2() and any other caller depends on.
LAST_ACC1 = None
LAST_ACC2 = None


def forward_backward2(p, bank, chunks, pos, UNK, K, aux_w=0.3, clip=1e9, want_grads=True):
    """One step of the two-layer model. aux_w weights layer 1's own next-token loss (0 disables it).

    Returns (loss, acc, (g, gbank), None, raw_grad_norm).
    """
    B, L = chunks.shape
    T = L - 1
    V, D = p["emb"].shape
    H = p["Wh1"].shape[0]
    emb = p["emb"].astype(np.float64)

    xs = emb[chunks[:, :-1]]                                   # (B,T,D)
    h1 = np.zeros((B, T + 1, H))
    h2 = np.zeros((B, T + 1, H))
    for t in range(T):
        h1[:, t + 1] = np.tanh(xs[:, t] @ p["Wx1"] + h1[:, t] @ p["Wh1"] + p["b1"])
        h2[:, t + 1] = np.tanh(h1[:, t + 1] @ p["Wx2"] + h2[:, t] @ p["Wh2"] + p["b2"])

    hs_out = h2.copy()
    if K > 0:
        out, bank_cache = TMB.forward_batch(bank, emb, h2[:, 1:], chunks[:, :-1], K)
        hs_out[:, 1:] = out
    else:
        bank_cache = None

    pre_d = xs @ p["Wd"]
    dd = np.maximum(pre_d, 0.0)
    pos = np.asarray(pos)

    def readout(hstates):
        hsel = hstates[:, pos + 1]
        s_h = np.sqrt(np.mean(hsel ** 2, axis=-1, keepdims=True) + 1e-8)
        u_h = hsel / s_h
        hin = u_h * p["gain_ro"]
        return hsel, s_h, u_h, hin

    hsel2, s_h2, u_h2, hin2 = readout(hs_out)
    dsel = dd[:, pos]
    z2 = hin2 @ p["Wp"] + dsel
    lg2 = z2 @ emb.T
    hsel1, s_h1, u_h1, hin1 = readout(h1)
    z1 = hin1 @ p["Wp1"]
    lg1 = z1 @ emb.T

    tg = chunks[:, 1:][:, pos].reshape(-1)
    n = len(tg)
    wts = (tg != UNK).astype(np.float64)
    wts = wts / max(wts.sum(), 1.0)

    def ce(lg):
        l2 = lg.reshape(-1, V).copy()
        l2[:, UNK] = -1e9
        pr = _softmax(l2, axis=1)
        return pr, float(-(wts * np.log(pr[np.arange(n), tg] + 1e-12)).sum())

    pr2, loss2 = ce(lg2)
    pr1, loss1 = ce(lg1)
    loss = loss2 + aux_w * loss1
    acc = float(((pr2.argmax(axis=1) == tg) & (wts > 0)).sum() / max((wts > 0).sum(), 1))
    global LAST_ACC1, LAST_ACC2
    LAST_ACC2 = acc
    LAST_ACC1 = float(((pr1.argmax(axis=1) == tg) & (wts > 0)).sum() / max((wts > 0).sum(), 1))
    if not want_grads:
        return loss, acc, None, None, 0.0

    def dlogits(pr, scale):
        d = pr.copy()
        d[np.arange(n), tg] -= 1.0
        return d * wts[:, None] * scale

    g = {k: np.zeros_like(v, dtype=np.float64) for k, v in p.items()}
    dhs_out = np.zeros((B, T + 1, H))
    dh1 = np.zeros((B, T + 1, H))
    dxs_from_dir = np.zeros((B, T, D))

    for lg_pr, z, hin, s_h, u_h, w_scale, target in ((pr2, z2, hin2, s_h2, u_h2, 1.0, "two"),
                                                     (pr1, z1, hin1, s_h1, u_h1, aux_w, "one")):
        dlg = dlogits(lg_pr, w_scale)
        dlgB = dlg.reshape(B, -1, V)
        g["emb"] += np.einsum("bkv,bkd->vd", dlgB, z.astype(np.float64), optimize=True)
        dz = np.einsum("bkv,vd->bkd", dlgB, emb, optimize=True)
        Wp = "Wp" if target == "two" else "Wp1"
        g[Wp] += hin.reshape(-1, H).T @ dz.reshape(-1, D)
        dhin = (dz @ p[Wp].astype(np.float64).T).reshape(-1, H)
        if target == "two":
            dp = dz                                           # the direct path shares the same dz
            dpre = np.zeros((B, T, D))
            dpre[:, pos] = dp * (pre_d[:, pos] > 0)
            g["Wd"] += xs.reshape(-1, D).T @ dpre.reshape(-1, D)
            dxs_from_dir = np.einsum("bte,de->btd", dpre, p["Wd"].astype(np.float64), optimize=True)
        u2 = u_h.reshape(-1, H)
        g["gain_ro"] += np.sum(dhin * u2, axis=0)
        du2 = dhin * p["gain_ro"]
        dh_sel = (du2 - np.mean(du2 * u2, axis=1, keepdims=True) * u2) / s_h.reshape(-1, 1)
        if target == "two":
            dhs_out[:, pos + 1] += dh_sel.reshape(B, -1, H)
        else:
            dh1[:, pos + 1] += dh_sel.reshape(B, -1, H)

    if K > 0:
        d_in = dhs_out[:, 1:].copy()
        gb, demb_b = TMB.backprop_batch(bank, emb, h2[:, 1:], chunks[:, :-1], K, d_in)
        gbank = {k: gb[k] for k in bank}
        g["emb"] += demb_b
        dhs_out[:, 1:] = d_in
    else:
        gbank = {}

    # ---- layer 2 recurrence
    dh2 = np.zeros((B, T + 1, H))
    dh2 += dhs_out
    dh1_from_l2 = np.zeros((B, T + 1, H))
    for t in range(T - 1, -1, -1):
        da = dh2[:, t + 1] * (1.0 - h2[:, t + 1] ** 2)
        g["b2"] += da.sum(axis=0)
        g["Wx2"] += h1[:, t + 1].T @ da
        g["Wh2"] += h2[:, t].T @ da
        dh1_from_l2[:, t + 1] += da @ p["Wx2"].T
        if t > 0:
            dh2[:, t] += da @ p["Wh2"].T

    # ---- layer 1 recurrence
    dh1 += dh1_from_l2
    dxs = np.zeros((B, T, D))
    for t in range(T - 1, -1, -1):
        da = dh1[:, t + 1] * (1.0 - h1[:, t + 1] ** 2)
        g["b1"] += da.sum(axis=0)
        g["Wx1"] += xs[:, t].T @ da
        g["Wh1"] += h1[:, t].T @ da
        dxs[:, t] += da @ p["Wx1"].T
        if t > 0:
            dh1[:, t] += da @ p["Wh1"].T
    if K > 0:
        dxs = dxs + dxs_from_dir
    for b in range(B):
        np.add.at(g["emb"], chunks[b, :-1], dxs[b])

    raw = float(np.sqrt(sum((v ** 2).sum() for v in g.values()) + sum((v ** 2).sum() for v in gbank.values())))
    return loss, acc, (g, gbank), None, raw


def verify2(V=7, D=3, H=4, K=2, L=4, B=2, seed=3, eps=1e-6, aux_w=0.3):
    """Finite-difference the whole two-layer step: both recurrences, both readouts, the bank and the direct path."""
    rng = np.random.default_rng(seed)
    p = {k: v.astype(np.float64) for k, v in init_model2(V, D, H, seed=seed).items()}
    bank = {k: v.astype(np.float64) for k, v in TM.init_params(H, D, V, K, seed=seed).items()}
    chunks = rng.integers(1, V, size=(B, L + 1))
    pos = np.arange(L - 2, L)
    UNK = 0

    def loss_of(pp, bb):
        l, a, _, _, _ = forward_backward2(pp, bb, chunks, pos, UNK, K, aux_w=aux_w, want_grads=False)
        return l

    l0, a0, (g, gbank), _, _ = forward_backward2(p, bank, chunks, pos, UNK, K, aux_w=aux_w)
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
    l0, w, where = verify2()
    print("two-layer model+bank step, loss %.6f" % l0)
    print("finite-difference: worst abs %.3e  at  %s" % (w, where))
    print("GATE:", "PASS" if w < 1e-6 else "FAIL")
