#!/usr/bin/env python3
"""READ COST - how many named concepts must a human actually read to understand one answer?

WHY THIS IS A SEPARATE NUMBER FROM "WIRES PER WORD". A wire is a non-zero weight into a word. A weight can be non-zero and still
contribute almost nothing to a particular prediction, and a reader does not have to read those. So the honest readability measure is
per PREDICTION: how many concepts carry meaningful contribution to the word the model chose.

WHAT IS COUNTED, per held-out window, on the model's own predicted word:
  * contributors   concepts whose share of that word's total absolute concept contribution is at least --share (default 5%)
  * ninety         the number of concepts needed to account for 90% of the total absolute contribution
  * wires          the non-zero wires into that word, for reference

Reported as median over windows with the 10th and 90th percentiles, because a mean over a long tail hides the reading cost.
This tool makes no accuracy claim and does not change any model; it only counts.
"""
import argparse, json, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "lens")); sys.path.insert(0, os.path.join(ROOT, "lens", "scripts"))
import lens
import chat_data as cd
from asst_mask import build_assistant_mask


def analyse(ckpt, data, max_windows, share):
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
    logits = H @ A + ab
    pred = logits.argmax(axis=1)
    keep = np.asarray(m, dtype=bool)
    rows_contrib, rows_ninety, rows_wires = [], [], []
    for i in np.nonzero(keep)[0]:
        w = int(pred[i])
        cont = np.abs(H[i] * A[:, w])
        tot = cont.sum()
        if tot <= 0:
            continue
        rows_contrib.append(int((cont >= share * cont.max()).sum()))
        csum = np.cumsum(np.sort(cont)[::-1]) / tot
        rows_ninety.append(int(np.searchsorted(csum, 0.90) + 1))
        rows_wires.append(int((A[:, w] != 0).sum()))
    f = lambda v: {"median": float(np.median(v)), "p10": float(np.percentile(v, 10)), "p90": float(np.percentile(v, 90)),
                   "mean": float(np.mean(v))} if v else None
    return {"checkpoint": os.path.basename(ckpt), "windows": len(rows_contrib), "share_threshold": share,
            "contributors": f(rows_contrib), "ninety_percent": f(rows_ninety), "wires_into_word": f(rows_wires)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoints", nargs="+", required=True)
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "chat", "prepared_bpe"))
    ap.add_argument("--max-windows", type=int, default=1200)
    ap.add_argument("--share", type=float, default=0.05)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    out = []
    print("%-34s %10s %10s %10s" % ("checkpoint", "contributors", "for 90%", "wires"))
    for c in a.checkpoints:
        r = analyse(c, a.data, a.max_windows, a.share)
        out.append(r)
        cc, nn, ww = r["contributors"], r["ninety_percent"], r["wires_into_word"]
        print("%-34s %10s %10s %10s" % (r["checkpoint"][:34],
              ("%d [%d-%d]" % (cc["median"], cc["p10"], cc["p90"])) if cc else "-",
              ("%d [%d-%d]" % (nn["median"], nn["p10"], nn["p90"])) if nn else "-",
              ("%d" % ww["median"]) if ww else "-"))
    print("\n(median with 10th-90th percentile across held-out windows; contributors = share >= %.0f%% of that word's total concept contribution)"
          % a.share * 1 if False else "\n(median with 10th-90th percentile across held-out windows; contributors = concepts carrying at least %.0f%% of that word's total concept contribution)" % (a.share * 100))
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)
        print("wrote %s" % a.json)


if __name__ == "__main__":
    main()
