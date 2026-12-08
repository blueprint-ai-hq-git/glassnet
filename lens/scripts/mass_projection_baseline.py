#!/usr/bin/env python3
"""MASS PROJECTION BASELINE - what does the new lever do to an ALREADY-TRAINED model, before any arm is spent on it?

WHY BEFORE THE ARM. This project's rule is that a comparison is fixed before the result exists. The mass lever (keep the fewest wires
that cover a chosen share of each word's weight) is about to be trained into an arm; this measures what the same projection does applied
AFTER training to the dense checkpoints, on held-out data, so the arm has something to be judged against that was measured first.

Reported per dense seed, on the same masked held-out positions:
  dense accuracy, accuracy after the projection at mass 0.90 with no cap, and with a cap of 20 (the wire count the current best sparse
  arm uses), plus the median and p90 wires per word each projection keeps.

A projection cannot create information, so the post-hoc number is an UPPER BOUND on nothing - it is simply a different way to reach a
wire count. If the trained arm cannot beat it, training the sparsity in bought nothing and that will be stated.
"""
import argparse, json, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "lens")); sys.path.insert(0, os.path.join(ROOT, "lens", "scripts"))
import lens
import chat_data as cd
from asst_mask import build_assistant_mask
from lens.mass_wiring import keep_counts


def run(ckpt, data, max_windows):
    net = lens.load(ckpt, device="cpu")
    W = int(net.W)
    ids = np.asarray(np.load(os.path.join(data, "ids_v12000.npy"), mmap_mode="r"))
    bounds = np.load(os.path.join(data, "bounds_v12000.npy")); split = np.load(os.path.join(data, "split_v12000.npy"))
    X, Y, sva = cd.make_windows(ids, bounds, split, W, which=1, return_index=True, max_windows=max_windows)
    X = np.asarray(X); Y = np.asarray(Y)
    vocab = json.load(open(os.path.join(data, "vocab_v12000.json")))
    is_asst, _ = build_assistant_mask(ids, bounds, vocab)
    m = is_asst[np.asarray(sva) + W]
    H = []
    for i in range(0, len(X), 128):
        H.append(np.asarray(net.forward_arrays(X[i:i + 128])["concepts"], dtype=np.float64))
    H = np.concatenate(H)
    A = np.asarray(net.answer.W.data, dtype=np.float64)
    ab = np.asarray(net.answer.b.data, dtype=np.float64)

    def acc(Am):
        L = H @ Am + ab
        pred = L.argmax(axis=1)
        return float(((pred == Y) & m).sum() / max(int(m.sum()), 1))

    def project(Am, mass, cap):
        counts = keep_counts(Am, mass=mass, floor=1, cap=cap)
        out = np.zeros_like(Am)
        Ab = np.abs(Am)
        for v in range(Am.shape[1]):
            k = counts[v]
            if k > 0:
                idx = np.argpartition(-Ab[:, v], k - 1)[:k]
                out[idx, v] = Am[idx, v]
        return out, counts

    base = acc(A)
    res = {"checkpoint": os.path.basename(ckpt), "dense": base, "rows": []}
    for mass, cap in ((0.90, None), (0.90, 20), (0.75, None)):
        Pj, counts = project(A, mass, cap)
        a = acc(Pj)
        res["rows"].append({"mass": mass, "cap": cap, "accuracy": a, "delta": a - base,
                            "wires_median": int(np.median(counts)), "wires_p90": int(np.percentile(counts, 90)),
                            "wires_max": int(counts.max())})
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoints", nargs="+", required=True)
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "chat", "prepared_bpe"))
    ap.add_argument("--max-windows", type=int, default=1500)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    out = []
    for c in a.checkpoints:
        r = run(c, a.data, a.max_windows)
        out.append(r)
        print("%s  dense %.4f" % (r["checkpoint"], r["dense"]))
        for row in r["rows"]:
            print("   mass %.2f cap %-4s -> %.4f (%+.4f)   wires median %d p90 %d max %d"
                  % (row["mass"], row["cap"] if row["cap"] else "none", row["accuracy"], row["delta"],
                     row["wires_median"], row["wires_p90"], row["wires_max"]))
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)
        print("wrote %s" % a.json)


if __name__ == "__main__":
    main()
