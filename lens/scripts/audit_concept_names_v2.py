#!/usr/bin/env python3
"""CONCEPT-NAME HONESTY, v2 - a test built to fail on a shuffled-label checkpoint.

WHY A NEW TEST. On 2026-12-06 the old audit gave 26 of 26 passing to a model trained on deliberately shuffled
concept targets, and gave the same verdict to the real model. It compared a column against its OWN label and
reported AUROC, which is high whenever the label is at all predictable from the input - so it praised a model
whose neurons mean something else entirely.

WHAT THIS MEASURES INSTEAD. For every concept column it computes AUROC against EVERY concept's label, then asks
one question per column: is the concept this column was named after the concept it discriminates BEST?
A neuron whose name is true should rank its own concept first out of all concepts. A neuron trained on
another concept's targets should rank THAT concept first, and therefore fail.

THE BAR, WRITTEN BEFORE RUNNING IT: this tool is only trusted if the shuffled-label checkpoint scores
materially lower than the real one on the same data with the same labels. A tool that reports both as equal
is discarded, however good the real model looks.
"""
import argparse, json, os, sys
import numpy as np

ROOT = os.environ.get("GLASSNET_ROOT") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "lens")); sys.path.insert(0, os.path.join(ROOT, "lens", "scripts"))
import lens


def auroc(score, target):
    target = np.asarray(target, bool)
    npos, nneg = int(target.sum()), int((~target).sum())
    if npos == 0 or nneg == 0:
        return float("nan")
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(len(score), float)
    ranks[order] = np.arange(1, len(score) + 1)
    # average ties
    s = score[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + j + 2) / 2.0
        i = j + 1
    return (ranks[target].sum() - npos * (npos + 1) / 2.0) / (npos * nneg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "chat", "prepared_bpe"))
    ap.add_argument("--window", type=int, default=64)
    ap.add_argument("--windows", type=int, default=1500)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    import chat_data as cd
    ids = np.asarray(np.load(os.path.join(a.data, "ids_v12000.npy"), mmap_mode="r"))
    bounds = np.load(os.path.join(a.data, "bounds_v12000.npy"))
    split = np.load(os.path.join(a.data, "split_v12000.npy"))
    X, _ = cd.make_windows(ids, bounds, split, a.window, which=1, max_windows=a.windows)
    net = lens.load(a.ckpt, device="cpu")
    H = np.asarray(net.forward_arrays(X)["concepts"], dtype=np.float64)
    names = [c.name for c in net.concepts]
    T = np.stack([np.asarray(c.labels(X), bool) for c in net.concepts], axis=1)   # windows x concepts
    k = len(names)
    A = np.zeros((k, k))
    for j in range(k):
        for i in range(k):
            A[j, i] = auroc(H[:, j], T[:, i])
    own = np.diag(A).copy()
    best = A.argmax(axis=1)
    hits = sum(1 for j in range(k) if best[j] == j)
    margins = np.array([own[j] - np.max(np.delete(A[j], j)) for j in range(k)])
    print("%s" % os.path.basename(a.ckpt))
    print("  windows %d, %d concept columns" % (len(X), k))
    print("  columns whose BEST concept is their own name: %d of %d (%.0f%%)" % (hits, k, 100.0 * hits / k))
    print("  own-concept AUROC: mean %.3f min %.3f max %.3f" % (own.mean(), np.nanmin(own), np.nanmax(own)))
    print("  margin own minus best-other: mean %+.3f, %d columns positive" % (margins.mean(), int((margins > 0).sum())))
    worst = np.argsort(margins)[:5]
    for j in worst:
        print("     weak: %-24s best match %-24s own %.3f best-other %.3f" % (names[j], names[best[j]], own[j], np.max(np.delete(A[j], j))))
    if a.json:
        json.dump({"ckpt": a.ckpt, "self_best": hits, "k": k, "own_mean": float(own.mean()),
                   "margin_mean": float(margins.mean()), "names": names,
                   "best": [names[b] for b in best], "A": A.tolist()}, open(a.json, "w"), indent=1)
        print("  wrote %s" % a.json)


if __name__ == "__main__":
    main()
