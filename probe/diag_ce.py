#!/usr/bin/env python3
"""diag_ce.py - isolate the training path: one answer layer, same loss, same optimizer, same data.

The reasoning net would not learn (ce stuck at ~2.35 against 2.3026 uniform). Rather than guess, train the smallest possible
model with exactly the same pieces: inputs -> one Dense -> multihead_ce. If THIS does not learn, the defect is in the loss or
the update, not in the reasoning architecture. If it does learn, the defect is in the deeper wiring.
"""
import os
import sys

import numpy as np

PROJ = os.environ.get("GLASSNET_PROJ") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJ)
sys.path.insert(0, os.path.join(PROJ, "probe"))

from lens import backend          # noqa: E402
from lens import tensor as T      # noqa: E402
from lens.model import Dense      # noqa: E402
from reasoning_transparency import SGDManual, gen, multihead_ce, onehot, STEPS, BASE   # noqa: E402


def main():
    rng = np.random.default_rng(12345)
    a, b, y, ci, nc = gen(4000, rng)
    X = np.concatenate([onehot(a), onehot(b)], axis=1).astype(np.float32)

    layer = Dense(X.shape[1], STEPS * BASE, np.random.default_rng(0), name="solo")
    opt = SGDManual(layer.parameters(), float(os.environ.get("DIAG_LR", "5")))
    print("solo softmax layer, no concepts, lr %s" % os.environ.get("DIAG_LR", "5"))
    for step in range(1, 121):
        j = np.random.default_rng(step).integers(0, len(X), 128)
        opt.zero_grad()
        x = T.Tensor(backend.to_dev(X[j]))
        logits = layer(x)
        loss = multihead_ce(logits, y[j], len(j))
        loss.backward()
        g = float(np.abs(backend.to_cpu(layer.W.grad)).mean())
        opt.step()
        if step in (1, 2, 5, 20, 60, 120):
            pred = layer(T.Tensor(backend.to_dev(X[:1000]))).data
            pred = backend.to_cpu(pred).reshape(-1, STEPS, BASE).argmax(axis=2)
            print("  step %3d  ce %.4f  mean|grad W| %.3e  per-digit acc %.3f"
                  % (step, float(backend.to_cpu(loss.data)), g, float((pred == y[:1000]).mean())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
