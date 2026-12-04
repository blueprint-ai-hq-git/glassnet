#!/usr/bin/env python3
"""Distance-sensitivity curve for the PLAIN chat control, to compare context use against ours.

WHY (2026-12-04). Our readable model reads about two tokens of its 64-token window: corrupting the
token one step back costs +4.25 nats, and everything 8+ steps back costs under 0.05. The plain
control beats us on assistant accuracy by a wide margin at 30 epochs. The question this answers is
whether that win comes from USING more of the window - which would mean the concept bottleneck is
costing context, not just precision - or from the same two tokens used better.

METHOD. Identical to lens/scripts/ctx_distance.py: destroy one token at a known distance back from
the prediction target and measure what it costs. Same 2,000 held-out windows, same seeds, so the two
curves are directly comparable. The plain model is evaluated with plain NumPy from its checkpoint.

The checkpoint is a throwaway comparison model; nothing here is published as a capability claim.
"""
import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "lens"))
sys.path.insert(0, os.path.join(ROOT, "lens", "scripts"))


def ce_and_acc(weights, X, Y, batch=256):
    emb, hW, hb, oW, ob = weights
    tot = 0.0
    correct = 0
    for i in range(0, len(X), batch):
        xb = np.asarray(X[i:i + batch])
        yb = np.asarray(Y[i:i + batch])
        flat = emb[xb].reshape(len(xb), -1).astype(np.float64)
        h = np.maximum(flat @ hW + hb, 0)
        lg = h @ oW + ob
        m = lg.max(axis=1, keepdims=True)
        z = lg - m
        logp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
        tot += float(-logp[np.arange(len(yb)), yb].sum())
        correct += int((lg.argmax(axis=1) == yb).sum())
    return tot / len(X), correct / len(X)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=os.path.join(ROOT, "lens", "runs", "chat", "plainchat30_s0_best.npz"))
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "chat", "prepared_bpe"))
    ap.add_argument("--windows", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(ROOT, "lens", "runs", "chat", "CTX-DISTANCE-PLAIN.json"))
    a = ap.parse_args()

    import chat_data as cd

    z = np.load(a.checkpoint, allow_pickle=False)
    meta = json.loads(str(z["__meta__"]))
    W = int(meta["window"])
    weights = [z["emb"], z["h1W"], z["h1b"], z["outW"], z["outb"]]
    print("checkpoint %s | params %s | epoch %s | window %d"
          % (os.path.basename(a.checkpoint), meta.get("params"), meta.get("epoch"), W))

    ids = np.asarray(np.load(os.path.join(a.data, "ids_v12000.npy"), mmap_mode="r"))
    bounds = np.load(os.path.join(a.data, "bounds_v12000.npy"))
    split = np.load(os.path.join(a.data, "split_v12000.npy"))
    X, Y = cd.make_windows(ids, bounds, split, W, which=1, max_windows=a.windows)
    vocab = int(meta["V"])
    print("%d held-out windows, vocab %d" % (len(X), vocab))

    rng = np.random.default_rng(a.seed)
    clean_ce, clean_acc = ce_and_acc(weights, X, Y)
    print("clean            ce %.4f  acc %.4f" % (clean_ce, clean_acc))

    rows = []
    for d in (1, 2, 4, 8, 12, 16, 24, 32, 48, W - 1):
        slot = W - d
        if slot < 0 or slot >= W:
            continue
        Xc = np.array(X, copy=True)
        Xc[:, slot] = rng.integers(0, vocab, size=len(Xc))
        ce, acc = ce_and_acc(weights, Xc, Y)
        rows.append({"distance_back": int(d), "ce": ce, "ce_increase": ce - clean_ce,
                     "acc": acc, "acc_drop": clean_acc - acc})
        print("distance %2d back  ce %.4f  (+%.4f)  acc %.4f  (-%.4f)"
              % (d, ce, ce - clean_ce, acc, clean_acc - acc))

    Xall = rng.integers(0, vocab, size=(len(X), W))
    ce_all, acc_all = ce_and_acc(weights, Xall, Y)
    print("all slots corrupt ce %.4f  (+%.4f)  acc %.4f" % (ce_all, ce_all - clean_ce, acc_all))

    json.dump({"checkpoint": os.path.basename(a.checkpoint), "window": W, "windows": len(X),
               "clean": {"ce": clean_ce, "acc": clean_acc}, "rows": rows,
               "all_corrupt": {"ce": ce_all, "acc": acc_all, "ce_increase": ce_all - clean_ce}},
              open(a.out, "w"), indent=1)
    print("wrote %s" % a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
