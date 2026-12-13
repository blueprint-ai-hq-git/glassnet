#!/usr/bin/env python3
"""plain_baseline_matched.py - same reasoning task, plain net sized to the readable chain.

The unmatched plain baseline (probe/plain_baseline.py) has 32,040 params. The readable chain that
scored 1.0000 exact is four Dense(101, 20) step learners. This file does not edit that chain. It
builds those four learners, counts their parameters, then trains a plain 2-hidden-layer net whose
counted parameter total is within +-10% of that number.

Hidden widths (47, 49) are the near-square pair whose Dense count is 8,159 against the chain's
8,160 (off by 1). The script re-counts both sides at runtime and refuses to train if the match
falls outside +-10%. Nothing here is a hardcoded accuracy.
"""
import json
import os
import sys
import time

import numpy as np

PROJ = os.environ.get("GLASSNET_PROJ") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJ)
sys.path.insert(0, os.path.join(PROJ, "probe"))

os.environ.setdefault("CHAIN_INPUT", "pair")

from lens import backend          # noqa: E402
from lens import tensor as T      # noqa: E402
from lens.model import Dense      # noqa: E402
from reasoning_chain import (INPUT_MODE, STEPS as CHAIN_STEPS, TOTALS,  # noqa: E402
                             StepLearner, in_dim)
from reasoning_transparency import (SGDManual, gen, multihead_ce, onehot,  # noqa: E402
                                    STEPS, BASE)

OUT = os.path.join(PROJ, "probe", "runs")
# Near-square pair among the off-by-1 candidates found by counting Dense params.
# Re-checked below against the live chain count; not trusted as a constant.
HIDDEN = (47, 49)


def nparams(params):
    return sum(int(np.asarray(backend.to_cpu(p.data)).size) for p in params)


def chain_param_count():
    """Count the architecture that was trained: 4 x Dense(in_dim, TOTALS), pair mode."""
    if INPUT_MODE != "pair":
        raise SystemExit("CHAIN_INPUT must be pair to match the trained chain (got %s)" % INPUT_MODE)
    if in_dim() != 101 or TOTALS != 20 or CHAIN_STEPS != 4:
        raise SystemExit("trained learner shape changed: in_dim=%s TOTALS=%s STEPS=%s, expected 101/20/4"
                         % (in_dim(), TOTALS, CHAIN_STEPS))
    learners = [StepLearner(i, np.random.default_rng(100 + i)) for i in range(CHAIN_STEPS)]
    shapes = []
    total = 0
    for L in learners:
        for p in L.parameters():
            sh = tuple(np.asarray(backend.to_cpu(p.data)).shape)
            shapes.append(sh)
            total += int(np.prod(sh))
    return total, shapes


class PlainNet:
    """2 hidden ReLU layers, no structure imposed: 80 digit inputs -> 40 digit logits."""

    def __init__(self, hidden=HIDDEN, seed=0):
        rng = np.random.default_rng(seed)
        self.hidden = tuple(hidden)
        self.l1 = Dense(STEPS * 2 * BASE, hidden[0], rng, name="l1")
        self.l2 = Dense(hidden[0], hidden[1], rng, name="l2")
        self.l3 = Dense(hidden[1], STEPS * BASE, rng, name="l3")

    def parameters(self):
        return self.l1.parameters() + self.l2.parameters() + self.l3.parameters()

    def forward(self, X):
        x = T.Tensor(backend.to_dev(np.asarray(X, np.float32)))
        h1 = T.relu(self.l1(x))
        h2 = T.relu(self.l2(h1))
        return self.l3(h2)

    def predict(self, X, bs=1000):
        out = []
        for i in range(0, len(X), bs):
            lg = backend.to_cpu(self.forward(X[i:i + bs]).data)
            out.append(lg.reshape(len(lg), STEPS, BASE).argmax(axis=2))
        return np.concatenate(out, axis=0)


def gradcheck(net, X, y, eps=1e-6):
    if hasattr(T, "set_dtype"):
        T.set_dtype("float64")
    try:
        chk = PlainNet(hidden=net.hidden, seed=1)
        multihead_ce(chk.forward(X), y, len(y)).backward()
        p = chk.l3.W
        ana = np.asarray(backend.to_cpu(p.grad), np.float64).copy()
        base = np.asarray(backend.to_cpu(p.data), np.float64).copy()
        idxs = list(np.ndindex(base.shape))[:40]
        num = np.zeros_like(ana)
        for idx in idxs:
            o = base[idx]
            p.data[idx] = o + eps
            lp = float(backend.to_cpu(multihead_ce(chk.forward(X), y, len(y)).data))
            p.data[idx] = o - eps
            lm = float(backend.to_cpu(multihead_ce(chk.forward(X), y, len(y)).data))
            p.data[idx] = o
            num[idx] = (lp - lm) / (2 * eps)
        mask = np.zeros_like(base, bool)
        for idx in idxs:
            mask[idx] = True
        scale = max(float(np.abs(num[mask]).max()), 1e-12)
        return float(np.abs(ana[mask] - num[mask]).max()) / scale
    finally:
        if hasattr(T, "set_dtype"):
            T.set_dtype("float32")


def main():
    chain_n, chain_shapes = chain_param_count()
    net = PlainNet()
    plain_n = nparams(net.parameters())
    rel = abs(plain_n - chain_n) / chain_n
    print("readable chain: %d params from %d tensors %s" % (chain_n, len(chain_shapes), chain_shapes))
    print("plain matched: hidden %s -> %d params, relative gap %.6f (limit 0.10)"
          % (net.hidden, plain_n, rel))
    if rel > 0.10:
        print("FAIL: parameter match outside +-10%")
        return 1

    rng = np.random.default_rng(2026)            # same seed as the readable chain and the unmatched plain net
    n_tr, n_va = 20000, 4000
    a, b, y, ci, nc = gen(n_tr, rng)
    av, bv, yv, civ, ncv = gen(n_va, rng)
    Xtr = np.concatenate([onehot(a), onehot(b)], axis=1)
    Xva = np.concatenate([onehot(av), onehot(bv)], axis=1)

    gerr = gradcheck(net, Xtr[:64], y[:64])
    gverdict = "PASS" if gerr < 1e-4 else "FAIL"
    print("plain matched gradient check (float64) before training: max error %.2e of gradient scale (tol 1e-4) -> %s"
          % (gerr, gverdict))
    if gerr >= 1e-4:
        return 1

    lr = float(os.environ.get("PLAIN_LR", "10"))
    epochs = int(os.environ.get("PLAIN_EPOCHS", "30"))
    bs = 128
    print("\n== plain matched baseline: %d params (chain %d), %d sums, %d epochs, lr %s, NO named steps =="
          % (plain_n, chain_n, n_tr, epochs, lr))
    opt = SGDManual(net.parameters(), lr)
    t0 = time.time()
    order = np.random.default_rng(7)
    for ep in range(1, epochs + 1):
        idx = order.permutation(n_tr)
        tot = 0.0
        nsteps = 0
        for i in range(0, n_tr, bs):
            j = idx[i:i + bs]
            opt.zero_grad()
            loss = multihead_ce(net.forward(Xtr[j]), y[j], len(j))
            loss.backward()
            opt.step()
            tot += float(backend.to_cpu(loss.data))
            nsteps += 1
        if ep % max(1, epochs // 5) == 0 or ep == epochs:
            pred = net.predict(Xva)
            print("  ep%-3d ce %.4f | per-position acc %.4f | exact 4-digit %.4f"
                  % (ep, tot / max(1, nsteps), float((pred == yv).mean()), float((pred == yv).all(axis=1).mean())))
    mins = (time.time() - t0) / 60.0

    pred = net.predict(Xva)
    per_pos = float((pred == yv).mean())
    exact = float((pred == yv).all(axis=1).mean())
    res = {
        "arm": "plain_baseline_matched",
        "design": "2-hidden ReLU %s, no named steps, no carry chaining" % (net.hidden,),
        "hidden": list(net.hidden),
        "params": plain_n,
        "chain_params": chain_n,
        "chain_shapes": [list(s) for s in chain_shapes],
        "param_relative_gap": rel,
        "param_match_within_10pct": True,
        "gradcheck_err": gerr,
        "gradcheck_dtype": "float64",
        "gradcheck": gverdict,
        "lr": lr,
        "epochs": epochs,
        "train_sums": n_tr,
        "heldout_sums": n_va,
        "per_position_accuracy": per_pos,
        "exact_4digit_accuracy": exact,
        "runtime_min": round(mins, 3),
        "protocol": "same gen seed 2026, 20000/4000, lr 10, 30 epochs, bs 128 as probe/plain_baseline.py",
    }
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "PLAIN-BASELINE-MATCHED.json")
    with open(path, "w") as f:
        json.dump(res, f, indent=1)
        f.write("\n")
    print("\nfinal: params %d (chain %d, gap %.6f) | per-position %.4f | exact 4-digit %.4f | gradcheck %s %.2e | %.3f min | saved %s"
          % (plain_n, chain_n, rel, per_pos, exact, gverdict, gerr, mins, path))
    return 0


if __name__ == "__main__":
    sys.exit(main())
