"""A gated linear cell state, written to answer the measurement in docs/history/SKIP-FEASIBILITY.md.

That probe showed memory cannot live inside a saturating nonlinearity: adding the old state back to a tanh recurrence raises its magnitude and destroys its sensitivity at the same
time. The structure it points at has a SEPARATE LINEAR state that never passes through tanh:

    c_{t+1} = f * c_t + i * v
        f = sigmoid(c Wf + x Wxf + bf)      forget gate
        i = sigmoid(c Wi + x Wxi + bi)      input gate
        v = tanh(c Wv  + x Wxv  + bv)       candidate

The carry c -> c is multiplicative and linear, so an old value can survive many steps at near-full magnitude while the gates decide how much enters and how much is erased.

Forward and backward are explicit, in plain NumPy, readable line by line. Nothing is trained here; tools/cell_selftest.py certifies the gradients against finite differences and measures
whether the structure holds memory to 16 steps on random weights - the precondition the arm's falsifier depends on.
"""
import numpy as np


def sig(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


def init(d, H, seed=0):
    r = np.random.default_rng(seed)
    P = {}
    for nm, shp in (("Wf", (H, H)), ("Wi", (H, H)), ("Wv", (H, H)),
                    ("Wxf", (d, H)), ("Wxi", (d, H)), ("Wxv", (d, H))):
        P[nm] = (r.standard_normal(shp) * 0.08).astype(np.float64)
    P["bf"] = np.ones(H) * 1.0     # carry starts open
    P["bi"] = np.zeros(H)
    P["bv"] = np.zeros(H)
    return P


def forward(P, xs, H, h0=None, c0=None):
    """xs: (T, d). Returns (c_states (T,H), cache). Closed-form, no nonlinearity on the carry."""
    T = xs.shape[0]
    c = np.zeros(H) if c0 is None else c0.copy()
    Cs, cache = [], []
    for t in range(T):
        x = xs[t]
        f = sig(c @ P["Wf"] + x @ P["Wxf"] + P["bf"])
        i = sig(c @ P["Wi"] + x @ P["Wxi"] + P["bi"])
        v = np.tanh(c @ P["Wv"] + x @ P["Wxv"] + P["bv"])
        c_new = f * c + i * v
        Cs.append(c_new.copy())
        cache.append(dict(x=x, c_prev=c, f=f, i=i, v=v))
        c = c_new
    return np.array(Cs), cache


def backward(P, cache, dc_direct):
    """dc_direct: (T,H) gradient on each c_t from the loss directly (e.g. d loss / d c_t).

    BPTT through the carry: the gradient arriving from step t+1 and the direct gradient at step t are summed BEFORE the gate derivatives are taken, because c_t feeds both the
    next carry and the loss. My first version took a single final-state gradient and could not represent a loss that touches every step, which the self-test caught immediately.
    """
    T = len(cache)
    g = {k: np.zeros_like(v) for k, v in P.items()}
    dc = np.zeros(P["Wf"].shape[0], dtype=np.float64)
    dc_direct = np.asarray(dc_direct, dtype=np.float64)
    for t in range(T - 1, -1, -1):
        dc = dc + dc_direct[t]
        ck = cache[t]
        x, c_prev, f, i, v = ck["x"], ck["c_prev"], ck["f"], ck["i"], ck["v"]
        gf = dc * c_prev * f * (1.0 - f)
        gi = dc * v * i * (1.0 - i)
        gv = dc * i * (1.0 - v * v)
        g["Wf"] += np.outer(c_prev, gf); g["Wxf"] += np.outer(x, gf); g["bf"] += gf
        g["Wi"] += np.outer(c_prev, gi); g["Wxi"] += np.outer(x, gi); g["bi"] += gi
        g["Wv"] += np.outer(c_prev, gv); g["Wxv"] += np.outer(x, gv); g["bv"] += gv
        # ROW-VECTOR CONVENTION: forward computes `c_prev @ Wf`, so the backward through that matmul is `gf @ Wf.T`.
        # The first version used Wf.T @ gf (the column-vector form) and was wrong; T=1 hid it because this line is never
        # reached at the final step, and its c_prev is zero there anyway.
        dc = dc * f + gf @ P["Wf"].T + gi @ P["Wi"].T + gv @ P["Wv"].T
    return g
