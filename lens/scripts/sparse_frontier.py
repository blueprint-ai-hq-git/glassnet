#!/usr/bin/env python3
"""SPARSE FRONTIER - is a 3-wire-per-word answer layer impossible, or was the first pruning simply bad?

WHY. Cutting the dense answer layer to its 3 largest weights per word drops held-out accuracy from 0.6068 to 0.0826, and
that number was being read as "the model needs a density penalty during training". But magnitude pruning throws away a whole
column's structure without asking whether the logits survive. This tool measures the honest frontier by SELECTING to preserve
the logits rather than to preserve the weights:

  magnitude   keep the k concepts whose |answer.W| is largest for that word
  fitted      for each word, greedily choose the k concepts that reconstruct that word's logit column across windows, then
              refit their coefficients. Columns are means-centred so the bias is not double-counted.

THE ONE THING THIS DOES NOT DO is select and evaluate on the same windows. Half the windows choose the sparse structure, the
other half score it, and both halves are reported. Selecting on the scoring half would inflate the result - that is the
mistake this split exists to prevent.

READING
  A  fitted stays near the dense score -> the information is there and sparsity is a fitting problem, not a training problem.
  B  fitted also collapses -> the dense layer is genuinely carrying the answer in many small parts, and a density penalty
     during training is the only route.
"""
import argparse, json, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "lens")); sys.path.insert(0, os.path.join(ROOT, "lens", "scripts"))
import lens
import chat_data as cd
from asst_mask import build_assistant_mask

KS = (1, 2, 3, 5, 10)


def omp_columns(G, b, k):
    """Greedy sparse reconstruction of every column of b in the metric of G. Returns (support mask, coefficients)."""
    K, V = b.shape
    sup = np.zeros((K, V), dtype=bool)
    coef = np.zeros((K, V))
    diag = np.sqrt(np.maximum(np.diag(G), 1e-12))
    for w in range(V):
        S = []
        r = b[:, w].copy()
        for _ in range(k):
            corr = np.abs(G @ r) / diag
            corr[S] = -1.0
            j = int(np.argmax(corr))
            S.append(j)
            Gs = G[np.ix_(S, S)]
            try:
                c = np.linalg.solve(Gs, b[S, w])
            except np.linalg.LinAlgError:
                c = np.linalg.lstsq(Gs, b[S, w], rcond=None)[0]
            r = b[:, w] - G[:, S] @ c
        sup[S, w] = True
        coef[S, w] = c
    return sup, coef


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=os.path.join(ROOT, "lens", "runs", "chat", "ours30wide_s0_best.npz"))
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "chat", "prepared_bpe"))
    ap.add_argument("--max-windows", type=int, default=3000)
    ap.add_argument("--json", default=os.path.join(ROOT, "lens", "runs", "chat", "SPARSE-FRONTIER.json"))
    a = ap.parse_args()

    net = lens.load(a.checkpoint, device="cpu")
    W = int(net.W)
    ids = np.asarray(np.load(os.path.join(a.data, "ids_v12000.npy"), mmap_mode="r"))
    bounds = np.load(os.path.join(a.data, "bounds_v12000.npy")); split = np.load(os.path.join(a.data, "split_v12000.npy"))
    X, Y, sva = cd.make_windows(ids, bounds, split, W, which=1, return_index=True, max_windows=a.max_windows)
    X = np.asarray(X); Y = np.asarray(Y)
    vocab = json.load(open(os.path.join(a.data, "vocab_v12000.json")))
    is_asst, _ = build_assistant_mask(ids, bounds, vocab)
    m = is_asst[np.asarray(sva) + W]

    H = []
    for i in range(0, len(X), 128):
        H.append(np.asarray(net.forward_arrays(X[i:i + 128])["concepts"], dtype=np.float64))
    H = np.concatenate(H)
    A = np.asarray(net.answer.W.data, dtype=np.float64)
    ab = np.asarray(net.answer.b.data, dtype=np.float64)

    # split the windows: select on one half, score on the other
    idx = np.random.default_rng(20261207).permutation(len(X))
    sel, sco = idx[: len(idx) // 2], idx[len(idx) // 2 :]
    Hs, Hc = H[sel], H[sco]

    def acc(Amat):
        L = Hc @ Amat + ab[None, :]
        pred = L.argmax(axis=1)
        mm = m[sco]
        return float(((pred == Y[sco]) & mm).sum() / max(int(mm.sum()), 1))

    print("%s: %d windows (%d select / %d score), %d concepts, %d words"
          % (os.path.basename(a.checkpoint), len(X), len(sel), len(sco), A.shape[0], A.shape[1]))
    base = acc(A)
    print("  dense baseline on the scoring half: %.4f" % base)

    # magnitude selection, coefficients untouched
    print("\n  k | magnitude pruning | fitted sparse (selected on the other half)")
    out = {"checkpoint": os.path.basename(a.checkpoint), "dense": base, "select_n": len(sel), "score_n": len(sco), "rows": []}
    # UNCENTRED on purpose. The first version centred the activations, fitted, then applied the coefficients to uncentred
    # activations at scoring time - which discards a constant term per word and made the fitted sparse model score WORSE
    # than naive magnitude pruning at every k. Concept activations are sigmoids, so their mean is large and that term
    # matters. Fitting in the same space that is scored is the only self-consistent choice.
    G = Hs.T @ Hs
    b_target = G @ A
    for k in KS:
        Am = np.zeros_like(A)
        keep = np.argsort(-np.abs(A), axis=0)[:k, :]
        np.put_along_axis(Am, keep, np.take_along_axis(A, keep, axis=0), axis=0)
        am = acc(Am)
        sup, coef = omp_columns(G, b_target, k)
        Af = coef
        af = acc(Af)
        out["rows"].append({"k": k, "magnitude": am, "fitted": af})
        print("  %2d | %.4f (%+.4f) | %.4f (%+.4f)" % (k, am, am - base, af, af - base))

    best = max(out["rows"], key=lambda r: r["fitted"])
    reading = ("A - fitted sparsity holds up: the dense layer is refittable, so a training-time density penalty is optional"
               if best["fitted"] >= base - 0.03 else
               "B - fitted sparsity also collapses: the answer really is carried by many small parts, so density must be trained in")
    print("\nbest fitted: k=%d at %.4f (dense %.4f)" % (best["k"], best["fitted"], base))
    print("READING: %s" % reading)
    out["reading"] = reading
    json.dump(out, open(a.json, "w"), indent=1)
    print("wrote %s" % a.json)


if __name__ == "__main__":
    main()
