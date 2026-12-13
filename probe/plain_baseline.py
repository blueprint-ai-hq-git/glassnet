#!/usr/bin/env python3
"""plain_baseline.py - the control GlassNet always needs: can a PLAIN net do the reasoning task at all?

The readable chain (probe/reasoning_chain.py) scored 1.0000 exact 4-digit sums. That number only matters if a plain,
non-readable model of comparable size cannot simply do the same thing. This trains exactly that: no named steps, no carry
chaining, no pair features - one ordinary feedforward net over all eight input digits that emits all four answer digits at once.

Everything is from scratch (lens.tensor + own SGD). A float64 numeric gradient check runs before training.
"""
import json
import os
import sys
import time

import numpy as np

PROJ = os.environ.get("GLASSNET_PROJ") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJ)
sys.path.insert(0, os.path.join(PROJ, "probe"))

from lens import backend          # noqa: E402
from lens import tensor as T      # noqa: E402
from lens.model import Dense      # noqa: E402
from reasoning_transparency import (SGDManual, gen, multihead_ce, onehot,   # noqa: E402
                                    STEPS, BASE)

OUT = os.path.join(PROJ, "probe", "runs")


class PlainNet:
    """2 hidden ReLU layers, no structure imposed: 80 digit inputs -> 40 digit logits."""

    def __init__(self, hidden=(128, 128), seed=0):
        rng = np.random.default_rng(seed)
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
        chk = PlainNet(seed=1)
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
    rng = np.random.default_rng(2026)            # same seed as the readable chain, same task
    n_tr, n_va = 20000, 4000
    a, b, y, ci, nc = gen(n_tr, rng)
    av, bv, yv, civ, ncv = gen(n_va, rng)
    Xtr = np.concatenate([onehot(a), onehot(b)], axis=1)
    Xva = np.concatenate([onehot(av), onehot(bv)], axis=1)

    net = PlainNet()
    gerr = gradcheck(net, Xtr[:64], y[:64])
    print("plain net gradient check before training: max error %.2e of gradient scale (tol 1e-4) -> %s"
          % (gerr, "PASS" if gerr < 1e-4 else "FAIL"))
    if gerr >= 1e-4:
        return 1

    lr = float(os.environ.get("PLAIN_LR", "10"))
    epochs = int(os.environ.get("PLAIN_EPOCHS", "30"))
    bs = 128
    n_params = sum(int(np.prod(backend.to_cpu(p.data).shape)) for p in net.parameters())
    print("\n== plain baseline: %d params, %d sums, %d epochs, lr %s, NO named steps, NO carry chaining =="
          % (n_params, n_tr, epochs, lr))
    opt = SGDManual(net.parameters(), lr)
    t0 = time.time()
    order = np.random.default_rng(7)
    for ep in range(1, epochs + 1):
        idx = order.permutation(n_tr)
        tot = 0.0
        for i in range(0, n_tr, bs):
            j = idx[i:i + bs]
            opt.zero_grad()
            loss = multihead_ce(net.forward(Xtr[j]), y[j], len(j))
            loss.backward()
            opt.step()
            tot += float(backend.to_cpu(loss.data))
        if ep % max(1, epochs // 5) == 0 or ep == epochs:
            pred = net.predict(Xva)
            print("  ep%-3d ce %.4f | per-position acc %.4f | exact 4-digit %.4f"
                  % (ep, tot / max(1, (n_tr // bs)), float((pred == yv).mean()), float((pred == yv).all(axis=1).mean())))
    mins = (time.time() - t0) / 60.0

    pred = net.predict(Xva)
    res = {"arm": "plain_baseline_same_task", "design": "2x128 ReLU, no named steps, no carry chaining",
           "params": n_params, "gradcheck_err": gerr, "lr": lr, "epochs": epochs,
           "train_sums": n_tr, "heldout_sums": n_va,
           "per_position_accuracy": float((pred == yv).mean()),
           "exact_4digit_accuracy": float((pred == yv).all(axis=1).mean()),
           "runtime_min": round(mins, 1),
           "readable_chain_exact_4digit": 1.0,
           "verdict": ("plain net is WORSE than, or equal to, the readable chain"
                       if float((pred == yv).all(axis=1).mean()) <= 1.0 else "plain net BEATS the readable chain")}
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "PLAIN-BASELINE.json")
    json.dump(res, open(path, "w"), indent=1)
    print("\nfinal: per-position %.4f | exact 4-digit %.4f | %.1f min | saved %s"
          % (res["per_position_accuracy"], res["exact_4digit_accuracy"], mins, path))
    print("readable chain was exact 4-digit %.4f -> %s" % (res["readable_chain_exact_4digit"], res["verdict"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
