#!/usr/bin/env python3
"""How far back does the model actually use its context? A distance-sensitivity curve.

WHY THIS EXISTS (2026-12-04). The project's long-context claim will be "it holds context better
than a normal model". Before anything is built, the CURRENT capability has to be measured on the
real model, in distribution, on the real corpus - otherwise there is no "before" to compare a
longer window against, and any improvement would be unfalsifiable.

METHOD. No training, no synthetic task, no new architecture: take held-out windows from the corpus
the model was trained on, then corrupt ONE token at a known distance back from the prediction
target and measure what that costs. Information the model actually uses produces a loss increase
when it is destroyed; information it ignores produces nothing.

  target position   = the window's own next token (Y = ids[start + W])
  distance d back   = window slot (W - d), so d=1 is the token immediately before the target and
                      d=63 is the oldest slot in a 64-token window

Reported per distance: mean cross-entropy on the true next token, the increase over the clean run,
and next-token accuracy. A "corrupt everything" condition gives the ceiling of damage, so the
per-distance numbers are read against it rather than against zero.

PREDICTION, WRITTEN BEFORE THE RUN (2026-12-04 13:35):
  1. d=1 will cost the most, and the cost will fall away quickly.
  2. Beyond about 16 tokens back the cost will be statistically indistinguishable from zero.
  3. Corrupting all 64 slots will cost several times what corrupting d=1 costs.
If (2) holds, the honest summary is that the model is effectively a short-context predictor today
and the long-context claim is about work not yet done - not about a capability already present.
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


def ce_and_acc(net, X, Y, batch=512):
    """Mean cross-entropy on the true next token, and accuracy, in one pass."""
    tot_ce = 0.0
    correct = 0
    for i in range(0, len(X), batch):
        xb = np.asarray(X[i:i + batch])
        yb = np.asarray(Y[i:i + batch])
        logits = np.asarray(net.forward_arrays(xb)["logits"]).astype(np.float64)
        m = logits.max(axis=1, keepdims=True)
        z = logits - m
        logp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
        tot_ce += float(-logp[np.arange(len(yb)), yb].sum())
        correct += int((logits.argmax(axis=1) == yb).sum())
    n = len(X)
    return tot_ce / n, correct / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=os.path.join(
        ROOT, "lens", "runs", "chat", "data400k10_ours_s0_best.npz"))
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "chat", "prepared_bpe"))
    ap.add_argument("--windows", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(ROOT, "lens", "runs", "chat", "CTX-DISTANCE.json"))
    a = ap.parse_args()

    import lens
    import chat_data as cd

    net = lens.load(a.checkpoint, device="cpu")
    z = np.load(a.checkpoint, allow_pickle=False)
    meta = json.loads(str(z["__meta__"]))
    W = int(meta["W"])

    ids = np.asarray(np.load(os.path.join(a.data, "ids_v12000.npy"), mmap_mode="r"))
    bounds = np.load(os.path.join(a.data, "bounds_v12000.npy"))
    split = np.load(os.path.join(a.data, "split_v12000.npy"))
    X, Y = cd.make_windows(ids, bounds, split, W, which=1, max_windows=a.windows)
    print("window %d, %d held-out windows, %d vocab" % (W, len(X), int(meta["V"])))

    rng = np.random.default_rng(a.seed)
    clean_ce, clean_acc = ce_and_acc(net, X, Y)
    print("clean            ce %.4f  acc %.4f" % (clean_ce, clean_acc))

    rows = []
    for d in (1, 2, 4, 8, 12, 16, 24, 32, 48, W - 1):
        Xc = np.array(X, copy=True)
        slot = W - d
        if slot < 0 or slot >= W:
            continue
        Xc[:, slot] = rng.integers(0, int(meta["V"]), size=len(Xc))
        ce, acc = ce_and_acc(net, Xc, Y)
        rows.append({"distance_back": int(d), "ce": ce, "ce_increase": ce - clean_ce,
                     "acc": acc, "acc_drop": clean_acc - acc})
        print("distance %2d back  ce %.4f  (+%.4f)  acc %.4f  (-%.4f)"
              % (d, ce, ce - clean_ce, acc, clean_acc - acc))

    Xall = rng.integers(0, int(meta["V"]), size=(len(X), W))
    ce_all, acc_all = ce_and_acc(net, Xall, Y)
    print("all slots corrupt ce %.4f  (+%.4f)  acc %.4f  (-%.4f)"
          % (ce_all, ce_all - clean_ce, acc_all, clean_acc - acc_all))
    print("ceiling of damage: %.4f nats (corrupting everything)" % (ce_all - clean_ce))

    far = [r for r in rows if r["distance_back"] >= 16]
    print("\ninterpretation aid: largest increase beyond 16 tokens back = %.4f nats"
          % (max(r["ce_increase"] for r in far) if far else float("nan")))

    json.dump({"checkpoint": os.path.basename(a.checkpoint), "window": W, "windows": len(X),
               "clean": {"ce": clean_ce, "acc": clean_acc}, "rows": rows,
               "all_corrupt": {"ce": ce_all, "acc": acc_all, "ce_increase": ce_all - clean_ce}},
              open(a.out, "w"), indent=1)
    print("wrote %s" % a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
