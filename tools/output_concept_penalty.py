"""Output-side concept supervision: make concept c's ANSWER row prefer c's own words.

WHY (docs/history/LOOK-INSIDE-INOUT.md). A concept neuron is a near-perfect detector on the way IN (trained-label AUROC 0.9997-0.9999)
and a diffuse knob on the way OUT: the share of its answer row landing on its own trained words is 0.0008 at the median, and ZERO of 53
concepts reach 0.05. The rank correlation between the two sides is -0.307, i.e. they are decoupled. lam_concept supervises only the
activations; the answer matrix is trained by next-token prediction alone, so its rows are broad, mildly code-flavoured directions and
explain() attributes answers to those rows. This term trains the missing half: the row must actually prefer the concept's own vocabulary.

    L(W) = mean_k [ logsumexp(W[k, :]) - logsumexp(W[k, own_k]) ]

Minimising it maximises the probability mass that concept k's answer row puts on its own words.

ANALYTIC GRADIENT (derived here, verified against finite differences in check()):

    dL/dW[k, j] = ( softmax(W[k, :])[j] - restricted_softmax(W[k, own_k])[j] ) / K_used

where restricted_softmax is the softmax over the concept's own ids only, placed back at those ids and zero elsewhere. The two terms are
exactly the "push toward own words" and "stay a distribution" parts, so the gradient never distorts tokens a concept does not own except
through the global normaliser - which is what keeps the term from becoming a blunt uniform pull.

This file is the standalone proof of the gradient. Nothing trains with it until check() passes.
"""
import numpy as np


def _lse(x):
    m = np.max(x)
    return float(m + np.log(np.exp(x - m).sum()))


def penalty(W, own):
    """W: (K, V) answer matrix. own: list of K index arrays (may be empty). Returns a Python float."""
    K = W.shape[0]
    vals = []
    for k in range(K):
        ids = own[k]
        if ids is None or len(ids) == 0:
            continue
        vals.append(_lse(W[k]) - _lse(W[k][ids]))
    return float(np.mean(vals)) if vals else 0.0


def penalty_and_grad(W, own):
    K, V = W.shape
    g = np.zeros_like(W)
    vals = []
    used = 0
    for k in range(K):
        ids = np.asarray(own[k])
        if ids.size == 0:
            continue
        used += 1
        row = W[k]
        m = row.max()
        q = np.exp(row - m); q /= q.sum()
        z = row[ids]
        mz = z.max()
        r = np.exp(z - mz); r /= r.sum()
        vals.append(_lse(row) - _lse(row[ids]))
        g[k] = q
        g[k, ids] -= r
    val = float(np.mean(vals)) if vals else 0.0
    if used:
        g /= used
    return val, g


def check(K=7, V=40, eps=1e-6, seed=0, own_min=3, own_max=9):
    rng = np.random.default_rng(seed)
    W = rng.standard_normal((K, V)).astype(np.float64)
    own = [np.sort(rng.choice(V, size=int(rng.integers(own_min, own_max)), replace=False)) for _ in range(K)]
    own[2] = np.array([], dtype=int)          # deliberately include a concept with no own words
    val, g = penalty_and_grad(W, own)
    num = np.zeros_like(W)
    for k in range(K):
        for j in range(V):
            old = W[k, j]
            W[k, j] = old + eps; vp = penalty(W, own)
            W[k, j] = old - eps; vm = penalty(W, own)
            W[k, j] = old
            num[k, j] = (vp - vm) / (2 * eps)
    abs_err = float(np.abs(num - g).max())
    denom = np.maximum(np.abs(num) + np.abs(g), 1e-12)
    rel_err = float((np.abs(num - g) / denom).max())
    print("scalar value            : %.10f" % val)
    print("max ABS error           : %.3e" % abs_err)
    print("max REL error           : %.3e" % rel_err)
    # directional sanity: mass on own words must RISE when the term is minimised by one gradient step
    def own_mass(Wm):
        tot = 0.0
        for k in range(K):
            if own[k].size == 0:
                continue
            r = Wm[k]; m = r.max(); q = np.exp(r - m); q /= q.sum()
            tot += q[own[k]].sum()
        return tot / max(1, sum(1 for k in range(K) if own[k].size))
    before = own_mass(W)
    Wn = W - 0.5 * g
    after = own_mass(Wn)
    print("own-word mass before    : %.6f" % before)
    print("own-word mass after 1 step: %.6f" % after)
    ok = (abs_err < 1e-6) and (after > before)
    print("VERDICT                 : %s" % ("GRADIENT CORRECT" if ok else "FAILED"))
    return ok


if __name__ == "__main__":
    import sys
    sys.exit(0 if check() else 1)
