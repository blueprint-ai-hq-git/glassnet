"""Batched state core: B chunks processed at once so the linear algebra is real BLAS work.

The single-chunk trainer does one 128-token chunk per step, which leaves the CPU mostly idle between
small matrix products. Here B chunks run as rows of one matrix, so every product is (B x H) @ (H x V).
Same equations, same gradients - only the batch shape changes, which is the honest way to measure a
speed-up: identical maths, different packing.
"""
import numpy as np


def zero_grads(p):
    return {k: np.zeros_like(v, dtype=np.float64) for k, v in p.items()}


def train_step(p, chunks, tgt_pos, UNK, lr, clip=1.0):
    """chunks: (B, T+1) int ids. Predicts token t+1 from positions t in tgt_pos. Returns loss, acc, gnorm."""
    B, L = chunks.shape
    D = p["emb"].shape[1]; H = p["Wh"].shape[0]; V = p["Wa"].shape[1]
    xs = p["emb"][chunks[:, :-1]].astype(np.float64)          # (B, T, D)
    T = L - 1
    hs = np.zeros((B, T + 1, H))
    for t in range(T):                                        # the only loop; every term is batched
        hs[:, t + 1] = np.tanh(xs[:, t] @ p["Wx"] + hs[:, t] @ p["Wh"] + p["b"])
    tg = chunks[:, 1:][:, tgt_pos]                            # (B, K)
    hsel = hs[:, np.asarray(tgt_pos) + 1]                     # (B, K, H)
    lg = hsel @ p["Wa"] + p["ba"]                             # (B, K, V)
    lg = lg.reshape(-1, V); tg = tg.reshape(-1)
    lg[:, UNK] = -1e9
    mx = lg.max(axis=1, keepdims=True); z = np.exp(lg - mx); pr = z / z.sum(axis=1, keepdims=True)
    loss = float(-np.log(pr[np.arange(len(tg)), tg] + 1e-12).mean())
    acc = float((pr.argmax(axis=1) == tg).mean())
    g = zero_grads(p)
    d = pr.copy(); d[np.arange(len(tg)), tg] -= 1.0; d /= len(tg)
    g["Wa"] += hsel.reshape(-1, H).T @ d
    g["ba"] += d.sum(axis=0)
    dlg = (d @ p["Wa"].T).reshape(B, -1, H)                   # (B, K, H)
    dh = np.zeros((B, T + 1, H))
    dh[:, np.asarray(tgt_pos) + 1] += dlg
    for t in range(T - 1, -1, -1):
        da = dh[:, t + 1] * (1.0 - hs[:, t + 1] ** 2)         # (B, H)
        g["b"] += da.sum(axis=0)
        g["Wx"] += xs[:, t].T @ da
        g["Wh"] += hs[:, t].T @ da
        # NOTE: np.add.at measured FASTER than a per-column np.bincount here (792 vs 641 scored
        # tokens/s at batch 32). Kept deliberately - see docs/history/SPEED-BATCHING.md.
        np.add.at(g["emb"], chunks[:, t], da @ p["Wx"].T)
        dh[:, t] += da @ p["Wh"].T
    norm = float(np.sqrt(sum((v ** 2).sum() for v in g.values())))
    s = min(1.0, clip / (norm + 1e-12))
    for k in p: p[k] = (p[k] - lr * s * g[k]).astype(np.float32)
    return loss, acc, norm


def ortho_recurrent(p, scale=1.0):
    """Project Wh onto an ORTHOGONAL matrix: every singular value at 1, not just the largest eigenvalue.

    Why this exists, measured rather than assumed (tools/saturation_probe.py on scan10_r10_ep1500.npz, the radius-1.0 checkpoint):
        Wh spectral radius 1.0000 | largest singular value 1.9601 | MEAN singular value 0.8424
        the memory operator diag(1 - tanh^2) @ Wh has mean singular value 0.7618
        tanh saturation: 0.00% of units beyond |preactivation| 2.0  (activations are tiny, mean 0.269)
    So the recurrence does not lose memory to tanh saturation - it loses it because the AVERAGE direction contracts 24% every step, which 0.7618^16 turns into 1.3%
    predicted retention (4.73% measured). `renorm_recurrent` constrains the spectral RADIUS, which is the wrong quantity for carrying a perturbation through time: a
    non-normal matrix can have radius 1.0 and still shrink almost everything.

    An orthogonal matrix has every singular value at 1, so nothing decays except what tanh itself contributes - and that was measured at essentially zero.

    QR with a deterministic sign convention gives the exact orthogonal factor; `scale` allows a slightly contractive version (<1) which often trains better because
    perfect gain everywhere makes the loss surface rougher.
    """
    W = p["Wh"].astype(np.float64)
    Q, R = np.linalg.qr(W)
    d = np.sign(np.diag(R))
    d[d == 0] = 1.0
    Q = Q * d
    p["Wh"] = (Q * float(scale)).astype(p["Wh"].dtype)
    return float(np.linalg.svd(Q, compute_uv=False).mean())


def renorm_mean_sv(p, target=1.0, key="Wh", cap=2.0):
    """Scale the recurrent matrix so the MEAN of its singular values equals target.

    This exists because a measurement said the spectral radius is the wrong knob. On a trained checkpoint
    (lens/runs/chat/td4x_r090_ep8000.npz) the memory operator diag(1-tanh^2) @ Wh had a mean singular value of 0.5613 while
    Wh's spectral radius was clamped to 0.9000 and its largest singular value was 2.1763. So the radius was satisfied, a few
    directions were exploding, and the AVERAGE direction - the one a stored fact actually travels along - was losing 44% of
    its perturbation per step and predicting 0.01% retention over 16 steps.

    Radius constrains the largest eigenvalue; retention is governed by the average singular value. This normalises the matrix
    the average actually depends on. It is my own implementation: an SVD, a rescale of the singular values, and a rebuild.
    """
    import numpy as _np
    W = p[key].astype(_np.float64)
    U, S, Vt = _np.linalg.svd(W, full_matrices=False)
    m = float(S.mean()) + 1e-12
    S2 = S * (target / m)
    # A CAP IS NOT OPTIONAL. Scaling every singular value up to lift the mean also inflates the largest one: measured on
    # td4x_r090_ep8000, lifting the mean 0.6153 -> 1.0000 took the largest singular value from 2.1763 to 3.5369, i.e. it traded
    # a contracting average for a MORE explosive maximum. So the top values are clipped afterwards, which pulls the mean
    # slightly under target - reported, not hidden.
    S2 = _np.minimum(S2, cap)
    p[key] = (U * S2) @ Vt
    return float(S.mean()), float(S2.mean()), float(S2.max())


def renorm_recurrent(p, target=1.0):
    """Keep the recurrent loop stable: rescale Wh to a target spectral radius.

    Why: at radius 3.4 the loop saturates tanh (slope 0.005) and every prompt produced the SAME state,
    making the model input-blind (docs/history/INPUT-BLIND-STATECORE.md). Recomputing the radius costs
    one eigen-decomposition of an HxH matrix, which is negligible against the step itself.
    """
    W = p["Wh"].astype(np.float64)
    r = float(np.max(np.abs(np.linalg.eigvals(W))))
    if r > 0:
        p["Wh"] = (W * (target / r)).astype(p["Wh"].dtype)
    return r
