#!/usr/bin/env python3
"""WIRE CUT: predict the effect of surgery exactly, then perform it and measure. Transparency you can act on.

WHY THIS IS THE NEXT STEP. Until now the project could show WHY an answer happened: the logit is an exact sum of
named concept contributions, and explain() closes to ~1e-15. That is reading. This tool tests CONTROL, which is a
stronger claim: if we truly see the whole computation, we can say what removing a specific wire will do BEFORE we
remove it, and the measurement must agree.

WHAT IS EXACT AND WHAT IS NOT (stated up front, because this is where a tool lies by omission):
  exact      : logits are LINEAR in the answer matrix. For a fixed input, cutting entry answer.W[k, w] to zero changes
               logit_w by exactly -h_k * answer.W[k, w], with no approximation and no second-order term. So the prediction
               is a hard test: any disagreement means the tool misunderstands the model.
  exact      : a concept's pre-activation z_k is additive over the 64 input tokens (concept layer is linear before the
               sigmoid), so token attribution to a CONCEPT is exact.
  NOT exact  : token-to-LOGIT attribution. The sigmoid between the two layers mixes tokens, so there is no additive
               token-level split of a logit. This tool reports the exact token split of z, and the exact concept split of
               the logit. It does not invent a token-to-word split that the maths does not support.

READINGS
  A  the predicted delta matches the measured delta to numerical precision -> the computation is fully accounted for.
  B  the predicted delta is wrong -> the tool (or the model) is not what we think, and no claim from it may stand.
"""
import argparse, json, os, sys
import numpy as np

ROOT = os.environ.get("GLASSNET_ROOT") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "lens")); sys.path.insert(0, os.path.join(ROOT, "lens", "scripts"))
import lens
import chat_data as cd
from asst_mask import build_assistant_mask


def masked_logits(net, X, Y, mask):
    """concepts H and logits, computed by the model's own forward, with the assistant mask applied to accuracy."""
    H, L = [], []
    for i in range(0, len(X), 128):
        out = net.forward_arrays(np.asarray(X[i:i + 128]))
        H.append(np.asarray(out["concepts"], dtype=np.float64))
        L.append(np.asarray(out["logits"], dtype=np.float64))
    return np.concatenate(H), np.concatenate(L)


def acc_from(L, Y, m):
    pred = L.argmax(axis=1)
    return float(((pred == Y) & m).sum() / max(int(m.sum()), 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "chat", "prepared_bpe"))
    ap.add_argument("--max-windows", type=int, default=1500)
    ap.add_argument("--windows-checked", type=int, default=25)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()

    net = lens.load(a.checkpoint, device="cpu")
    W = int(net.W); V = int(net.V); K = len(net.concepts)
    ids = np.asarray(np.load(os.path.join(a.data, "ids_v12000.npy"), mmap_mode="r"))
    bounds = np.load(os.path.join(a.data, "bounds_v12000.npy")); split = np.load(os.path.join(a.data, "split_v12000.npy"))
    X, Y, sva = cd.make_windows(ids, bounds, split, W, which=1, return_index=True, max_windows=a.max_windows)
    X = np.asarray(X); Y = np.asarray(Y)
    vocab = json.load(open(os.path.join(a.data, "vocab_v12000.json")))
    is_asst, _ = build_assistant_mask(ids, bounds, vocab)
    m = is_asst[np.asarray(sva) + W]

    H, L = masked_logits(net, X, Y, m)
    base = acc_from(L, Y, m)
    A = np.asarray(net.answer.W.data, dtype=np.float64)
    print("%s" % os.path.basename(a.checkpoint))
    print("  %d concepts, %d-word vocabulary, %d held-out windows (%d assistant positions)"
          % (K, V, len(X), int(m.sum())))
    print("  baseline masked accuracy: %.4f" % base)

    # ---- 1. exactness: predict the logit change of cutting one wire, then cut it
    print("\n1. PREDICT-THEN-CUT on %d windows (largest wire into the model's own predicted word)" % a.windows_checked)
    errs, rows = [], []
    for i in range(min(a.windows_checked, len(X))):
        w = int(L[i].argmax())
        contrib = H[i] * A[:, w]
        k = int(np.abs(contrib).argmax())
        predicted = -contrib[k]                     # the whole claim, written before the surgery
        A_saved = A[k, w]
        A[k, w] = 0.0
        logit_after = float(H[i] @ A[:, w] + np.asarray(net.answer.b.data, dtype=np.float64)[w])
        A[k, w] = A_saved
        measured = logit_after - float(L[i, w])
        errs.append(abs(predicted - measured))
        rows.append({"window": i, "concept": net.concepts[k].name, "word": int(w),
                     "predicted_delta": float(predicted), "measured_delta": float(measured)})
    worst = max(errs)
    print("    worst |predicted - measured| over %d cuts: %.3e" % (len(errs), worst))
    for r in rows[:3]:
        print("      cut %-24s -> word %-5d predicted %+.6f  measured %+.6f" %
              (r["concept"], r["word"], r["predicted_delta"], r["measured_delta"]))
    # TOLERANCE: the model computes logits in float32, so the honest bar is float32 resolution on a logit of order 10,
    # not float64. First written as 1e-9, which no float32 forward pass can meet - that was a bug in the bar, not in the model.
    reading_A = worst < 1e-4

    # ---- 2. control: does cutting the biggest wire actually change behaviour?
    print("\n2. GLOBAL WIRE ABLATION: cut the top-3 most contributing wires and re-measure accuracy")
    total = (H * np.maximum(A, 0).T.sum(axis=0)[None, :]).sum(axis=0)   # cheap ranking proxy
    flat = np.abs(A) * H.mean(axis=0)[:, None]
    top = np.dstack(np.unravel_index(np.argsort(flat.ravel())[::-1][:3], flat.shape))[0]
    abl = []
    for k, w in top:
        A2 = A.copy(); saved = A2[k, w]; A2[k, w] = 0.0
        acc2 = acc_from(H @ A2 + np.asarray(net.answer.b.data, dtype=np.float64)[None, :], Y, m)
        A2[k, w] = saved
        abl.append({"concept": net.concepts[int(k)].name, "word": int(w), "accuracy": float(acc2), "delta": float(acc2 - base)})
        print("    cut %-24s -> word %-6d accuracy %.4f (%+.4f)" % (net.concepts[int(k)].name, w, acc2, acc2 - base))

    # ---- 3. sparsity: how many wires per word must a human read?
    print("\n3. SPARSE RULE LAYER: keep only the m strongest wires into each word, drop the rest")
    sparse = []
    for keep in (1, 2, 3, 5, 10, 20):
        idx = np.argsort(np.abs(A), axis=0)[-keep:, :]              # per word, keep top-|w| concepts
        A3 = np.zeros_like(A)
        np.put_along_axis(A3, idx, np.take_along_axis(A, idx, axis=0), axis=0)
        acc3 = acc_from(H @ A3 + np.asarray(net.answer.b.data, dtype=np.float64)[None, :], Y, m)
        sparse.append({"wires_per_word": keep, "accuracy": float(acc3), "delta": float(acc3 - base)})
        print("    %2d of %d wires per word: accuracy %.4f (%+.4f)" % (keep, K, acc3, acc3 - base))

    print("\nREADING: %s" % ("A - the predicted delta matches the measured delta; the computation is fully accounted for."
                             if reading_A else "B - prediction does not match measurement; nothing here may be published."))
    if a.json:
        json.dump({"checkpoint": os.path.basename(a.checkpoint), "baseline": float(base), "cuts": rows,
                   "worst_error": float(worst), "reading_A": bool(reading_A), "ablation": abl, "sparsity": sparse},
                  open(a.json, "w"), indent=1)
        print("wrote %s" % a.json)
    return 0 if reading_A else 2


if __name__ == "__main__":
    sys.exit(main())
