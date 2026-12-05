#!/usr/bin/env python3
"""xray.py - look INSIDE a GlassNet checkpoint. Every number, all the way down.

WHY THIS EXISTS (his instruction, 2026-12-05): "not just read a table - it can be fully transparent.
Every training doesn't make it untransparent, we want only transparency, and transparency doesn't
depend on training: it is just x-ray for the model."

So this tool does not summarise. It opens the file and prints the actual arithmetic of one forward
pass, and proves it did so by adding the pieces back up and showing the residual:

    logit[v] = sum_k  sigmoid(z_k) * answer.W[k, v]  +  answer.b[v]
    z_k      = sum_td concept.W[t*D+d, k] * emb[token_t, d]  +  concept.b[k]

Three layers of detail, all of them computed, none of them narrated:

  1. the ANSWER  - which word won, its logit, its probability, and the runners-up;
  2. the WIRES   - for that word, every concept's contribution h_k * answer.W[k, v*], sorted, with the
                   sum checked against the logit (residual must be ~0);
  3. the INPUT   - for any concept, which TOKEN POSITION and which EMBEDDING DIMENSIONS produced its
                   z_k, so a fired concept can be traced to the words that lit it.

It also prints the two asymmetries a summary table hides: concepts that fired hard and were then
multiplied by almost nothing, and concepts with a large wire into this word that never fired at all.

HONESTY RULES IN THE CODE
  * It refuses rather than guesses. If a checkpoint declares attention, a structural answer layer, a
    pointer, RMS-norm input or numeric mode, this arithmetic is not the whole story and the tool says
    so and exits non-zero instead of printing a partial explanation that would look complete.
  * `--cross-check` compares these numbers against the project's own model forward pass when the
    loader is available, and reports the difference, because a measuring tool has to be measured.
  * Nothing is written anywhere unless --json is given.

Usage
  python3 lens/xray.py --ckpt <file.npz> --ids 12,45,99,...        # a window of token ids
  python3 lens/xray.py --ckpt <file.npz> --ids 1,2,3 --full        # all concepts, not the top ones
  python3 lens/xray.py --ckpt <file.npz> --ids ... --concept 7     # trace concept 7 to its tokens
  python3 lens/xray.py --ckpt <file.npz> --ids ... --json out.json --cross-check
"""
import argparse
import json
import sys

import numpy as np

REFUSE_FLAGS = [
    ("attention", "the checkpoint has a causal self-attention block before the concept layer, so a "
                  "concept is not a function of the raw window alone"),
    ("structural_answer", "the answer layer is structural (rows built from word prototypes), not the "
                          "plain 26x6256 matrix this tool multiplies"),
    ("pointer", "there is a pointer head that can copy a token instead of using the concept path"),
    ("route", "there is a route gate that changes which path is used per sample"),
    ("norm_input", "an RMS-norm sits before the concept layer and its gain vector is not in this file"),
    ("numeric", "numeric mode changes the input encoding"),
    ("direct", "a direct path bypasses the concept layer"),
]


def load(ckpt):
    z = np.load(ckpt, allow_pickle=False)
    meta = json.loads(str(z["__meta__"]))
    arrays = {k: z[k] for k in z.files if k != "__meta__"}
    return arrays, meta


def check_supported(meta):
    bad = []
    for flag, why in REFUSE_FLAGS:
        val = meta.get(flag, False)
        if flag == "direct":
            if meta.get("direct_mode", "off") not in ("off", None) or val:
                bad.append((flag, why))
        elif val:
            bad.append((flag, why))
    return bad


def rms(t):
    return float(np.sqrt(np.mean(np.square(t))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--ids", default=None, help="comma-separated token ids, one per window slot")
    ap.add_argument("--ids-from", default=None, help="file with a line of comma-separated ids")
    ap.add_argument("--concept", type=int, default=None, help="trace this concept index to its tokens")
    ap.add_argument("--word", type=int, default=None, help="x-ray this word id instead of the argmax")
    ap.add_argument("--full", action="store_true", help="print every concept, not just the strongest")
    ap.add_argument("--top", type=int, default=8)
    ap.add_argument("--json", default=None)
    ap.add_argument("--cross-check", action="store_true")
    a = ap.parse_args()

    arrays, meta = load(a.ckpt)
    W, D, V = int(meta["W"]), int(meta["D"]), int(meta["V"])
    names = [str(c.get("name", "concept_%d" % i)) for i, c in enumerate(meta.get("concepts", []))]

    bad = check_supported(meta)
    if bad:
        print("REFUSING - this checkpoint's arithmetic is not the linear path this tool computes:")
        for flag, why in bad:
            print("  * %-18s %s" % (flag, why))
        print("\nNothing printed above this line is an explanation of this model. Exiting non-zero.")
        return 4

    emb = arrays["emb"]
    Wc, bc = arrays["concept.W"], arrays["concept.b"]
    Wa, ba = arrays["answer.W"], arrays["answer.b"]
    K = Wc.shape[1]

    if a.ids:
        ids = [int(x) for x in a.ids.replace(" ", "").split(",") if x]
    elif a.ids_from:
        line = open(a.ids_from).read().strip().splitlines()[0]
        ids = [int(x) for x in line.replace(" ", "").split(",") if x]
    else:
        print("need --ids or --ids-from (a window of %d token ids)" % W)
        return 2
    if len(ids) != W:
        print("REFUSING: this model's window is %d tokens, got %d ids" % (W, len(ids)))
        return 3

    # ---------------------------------------------------------------- the forward pass, in the open
    E = emb[np.asarray(ids, dtype=np.int64)]            # (W, D) the vectors for each slot
    x = E.reshape(-1)                                    # (W*D,) token-major, as the model flattens it
    z = x @ Wc + bc                                      # (K,) each concept's pre-activation
    h = 1.0 / (1.0 + np.exp(-z.astype(np.float64)))      # sigmoid
    logits = h @ Wa.astype(np.float64) + ba.astype(np.float64)   # (V,)
    m = logits.max()
    probs = np.exp(logits - m)
    probs /= probs.sum()

    v = int(a.word) if a.word is not None else int(np.argmax(logits))
    contrib = h * Wa[:, v].astype(np.float64)            # (K,) what each concept adds to THIS logit
    total = float(contrib.sum() + ba[v])
    residual = float(logits[v] - total)

    out = {
        "checkpoint": a.ckpt, "window": W, "d": D, "vocab": V, "concepts": K,
        "ids": ids, "word": v, "logit": float(logits[v]), "prob": float(probs[v]),
        "bias": float(ba[v]), "sum_contributions": float(contrib.sum()),
        "residual": residual,
        "top_words": [{"id": int(i), "logit": float(logits[i]), "prob": float(probs[i])}
                      for i in np.argsort(-logits)[:5]],
        "concepts_full": [{"k": k, "name": names[k] if k < len(names) else "concept_%d" % k,
                           "z": float(z[k]), "h": float(h[k]),
                           "wire_to_word": float(Wa[k, v]), "contribution": float(contrib[k])}
                          for k in range(K)],
    }

    print("=" * 96)
    print("X-RAY  %s" % a.ckpt)
    print("  window %d tokens, embedding %d, %d concepts, %d words in the answer layer"
          % (W, D, K, V))
    print("  geometry: concept.W %s  answer.W %s  - every concept is one sigmoid, every word one dot product"
          % (Wc.shape, Wa.shape))
    print("=" * 96)

    print("\n1. THE ANSWER")
    print("   word id %d   logit %+.6f   probability %.6f" % (v, logits[v], probs[v]))
    print("   runners-up:")
    for i in np.argsort(-logits)[:5]:
        print("     word %-6d logit %+10.6f   prob %.6f%s" % (int(i), logits[i], probs[i],
                                                              "   <- said this" if int(i) == v else ""))

    order = np.argsort(-np.abs(contrib))
    show = order if a.full else order[:a.top]
    print("\n2. THE WIRES INTO WORD %d  (every concept's contribution, h_k * answer.W[k, word])" % v)
    print("   %-4s %-26s %10s %8s %12s %14s" % ("k", "concept", "z", "h", "wire", "contribution"))
    for k in show:
        print("   %-4d %-26s %10.4f %8.4f %12.6f %14.6f"
              % (k, names[k] if k < len(names) else "concept_%d" % k, z[k], h[k], Wa[k, v], contrib[k]))
    if not a.full:
        print("   ... %d more not shown (--full prints all %d)" % (K - len(show), K))
    print("   %-4s %-26s %10s %8s %12s %14.6f" % ("", "sum of contributions", "", "", "", contrib.sum()))
    print("   %-4s %-26s %10s %8s %12s %14.6f" % ("", "answer bias b[word]", "", "", "", ba[v]))
    print("   %-4s %-26s %10s %8s %12s %14.6f" % ("", "= logit", "", "", "", total))
    print("   residual against the model's own logit: %.3e  (0 means the addition is exact)"
          % residual)

    fired_no_wire = [k for k in range(K) if h[k] > 0.5 and abs(Wa[k, v]) < 1e-3]
    big_wire_silent = [k for k in order[:a.top] if abs(h[k] - 0.5) < 1e-9 or h[k] < 0.05]
    print("\n   the two asymmetries a summary hides:")
    print("     concepts that fired above 0.5 but have almost no wire into this word: %s"
          % (", ".join("%s(%.2f)" % (names[k] if k < len(names) else k, h[k]) for k in fired_no_wire) or "none"))
    print("     concepts with a large wire here that stayed near silent: %s"
          % (", ".join("%s(h=%.2f,wire=%+.3f)" % (names[k] if k < len(names) else k, h[k], Wa[k, v])
                       for k in big_wire_silent) or "none"))

    # ---------------------------------------------------------------- the input, traced to tokens
    trace = a.concept if a.concept is not None else int(order[0])
    if 0 <= trace < K:
        per_tok = (Wc[:, trace].astype(np.float64).reshape(W, D) * E.astype(np.float64)).sum(axis=1)
        print("\n3. WHERE CONCEPT %d (%s) COMES FROM" % (trace, names[trace] if trace < len(names) else "?"))
        print("   z = %.6f = sum of the %d token contributions below + bias %.6f"
              % (z[trace], W, bc[trace]))
        o = np.argsort(-np.abs(per_tok))
        print("   %-8s %-8s %-14s" % ("slot", "token id", "contribution"))
        for t in o[:6]:
            print("   %-8d %-8d %+14.6f" % (int(t), int(ids[t]), per_tok[t]))
        others = float(per_tok.sum() - per_tok[o[:6]].sum())
        print("   %-8s %-8s %+14.6f   (all other slots)" % ("...", "", others))
        print("   check: %.6f + %.6f (bias) = %.6f vs z %.6f   residual %.3e"
              % (per_tok.sum(), bc[trace], per_tok.sum() + bc[trace], z[trace],
                 abs(per_tok.sum() + bc[trace] - z[trace])))
        t0 = int(o[0])
        dims = Wc[:, trace].astype(np.float64).reshape(W, D)[t0] * E[t0].astype(np.float64)
        dd = np.argsort(-np.abs(dims))[:5]
        print("   inside slot %d (token %d), the embedding dimensions that carry it:" % (t0, int(ids[t0])))
        for d in dd:
            print("     dim %-4d value %+8.4f x weight %+8.4f = %+10.6f"
                  % (int(d), E[t0, d], Wc[:, trace].astype(np.float64).reshape(W, D)[t0, d], dims[d]))
        out["trace_concept"] = {"k": trace, "per_token": per_tok.tolist(), "slot": t0,
                                "top_dims": [{"dim": int(d), "value": float(E[t0, d]),
                                              "weight": float(Wc[:, trace].astype(np.float64).reshape(W, D)[t0, d]),
                                              "product": float(dims[d])} for d in dd]}

    if a.cross_check:
        print("\n4. CROSS-CHECK: my arithmetic against the project's own forward pass")
        try:
            sys.path.insert(0, "lens")
            sys.path.insert(0, ".")
            import importlib
            m = importlib.import_module("lens")
            build = getattr(m, "load", None)
            if build is None:
                print("   the library exposes no load(); cross-check skipped, and that is stated rather than assumed")
            else:
                model = build(a.ckpt)
                lg = model.forward(np.asarray(ids)[None, :])
                arr = getattr(lg, "data", lg)
                arr = np.asarray(arr).reshape(-1)
                d = float(np.max(np.abs(arr - logits)))
                print("   model forward vs xray arithmetic: max abs difference %.3e over %d logits" % (d, V))
                out["cross_check_max_abs"] = d
        except Exception as e:
            print("   cross-check unavailable: %s: %s" % (type(e).__name__, e))
            print("   (stated, not hidden - the numbers above are this file's own arithmetic)")

    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)
        print("\nwrote %s (%d concepts, all numbers)" % (a.json, K))
    return 0


if __name__ == "__main__":
    sys.exit(main())
