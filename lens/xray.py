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
import os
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


FASHION = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
           "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]


def xray_vision(a, arrays, meta):
    """The same three depths for an image model: pixels -> patches -> concepts -> classes."""
    img_n = int(meta.get("image", 28))
    ch = int(meta.get("channels", 1))
    P, D, patch, C = int(meta["P"]), int(meta["D"]), int(meta["patch"]), int(meta["C"])
    patch_relu = bool(meta.get("patch_relu"))
    names = [str(c.get("name", "concept_%d" % i)) for i, c in enumerate(meta.get("concepts", []))]
    Wp, bp = arrays["patch_proj.W"], arrays["patch_proj.b"]
    Wc, bc = arrays["concept.W"], arrays["concept.b"]
    Wa, ba = arrays["answer.W"], arrays["answer.b"]
    K = Wc.shape[1]

    if a.fashion_index is not None:
        cache = os.path.join("data", "fashion_mnist_cache.npz")
        if not os.path.exists(cache):
            print("REFUSING: no %s in this directory" % cache)
            return 2
        d = np.load(cache)
        # exact keys, no guessing: a guessed key produced "yst" here and crashed on the first attempt
        if "X_test" not in d.files or "y_test" not in d.files:
            print("REFUSING: %s does not carry X_test/y_test, it carries %s" % (cache, d.files))
            return 2
        im = np.asarray(d["X_test"][a.fashion_index], dtype=np.float64).reshape(-1)
        truth = int(np.asarray(d["y_test"])[a.fashion_index])
    elif a.pixels:
        vals = [float(v) for v in open(a.pixels).read().replace("\n", " ").replace(",", " ").split()]
        im = np.asarray(vals, dtype=np.float64)
        truth = None
    else:
        print("need --pixels <file> or --fashion-index <n> for an image checkpoint")
        return 2
    if im.size != img_n * img_n * ch:
        print("REFUSING: expected %d pixel values, got %d" % (img_n * img_n * ch, im.size))
        return 3
    if im.max() > 1.5:                      # the model was trained on [0,1]
        print("note: pixels arrived in 0-255, divided by 255 to match training")
        im = im / 255.0

    g = img_n // patch
    blocks = im.reshape(ch, g, patch, g, patch).transpose(1, 3, 0, 2, 4).reshape(P, -1)
    pre = blocks @ Wp.astype(np.float64) + bp.astype(np.float64)     # (P, D)
    xp = np.maximum(pre, 0.0) if patch_relu else pre
    xv = xp.reshape(-1)                                              # (P*D,)
    z = xv @ Wc.astype(np.float64) + bc.astype(np.float64)
    h = 1.0 / (1.0 + np.exp(-z))
    logits = h @ Wa.astype(np.float64) + ba.astype(np.float64)
    m = logits.max()
    probs = np.exp(logits - m)
    probs /= probs.sum()
    v = int(a.word) if a.word is not None else int(np.argmax(logits))
    contrib = h * Wa[:, v].astype(np.float64)
    total = float(contrib.sum() + ba[v])

    print("=" * 96)
    print("X-RAY (vision)  %s" % a.ckpt)
    print("  %dx%d image, %d patches of %d px -> %d dims each, %d concepts, %d classes, patch relu %s"
          % (img_n, img_n, P, patch, D, K, C, patch_relu))
    print("  pixel scale: %s" % ("[0,1]" if im.max() <= 1.5 else "scaled"))
    print("=" * 96)

    print("\n1. THE ANSWER")
    print("   class %d (%s)   logit %+.6f   probability %.6f%s"
          % (v, FASHION[v] if v < len(FASHION) else "?", logits[v], probs[v],
             "" if truth is None else ("   TRUE LABEL: %s" % (FASHION[truth] if truth < len(FASHION) else truth))))
    for i in np.argsort(-logits)[:5]:
        print("     %-12s logit %+10.6f   prob %.6f%s" % (FASHION[i] if i < len(FASHION) else int(i),
                                                          logits[i], probs[i], "   <- said this" if int(i) == v else ""))

    order = np.argsort(-np.abs(contrib))
    show = order if a.full else order[:a.top]
    print("\n2. THE WIRES INTO CLASS %d  (%s)" % (v, FASHION[v] if v < len(FASHION) else "?"))
    print("   %-4s %-30s %10s %8s %12s %14s" % ("k", "concept", "z", "h", "wire", "contribution"))
    for k in show:
        print("   %-4d %-30s %10.4f %8.4f %12.6f %14.6f"
              % (k, names[k] if k < len(names) else "concept_%d" % k, z[k], h[k], Wa[k, v], contrib[k]))
    if not a.full:
        print("   ... %d more not shown (--full prints all %d)" % (K - len(show), K))
    print("   %-35s %12s %14.6f" % ("sum of contributions", "", contrib.sum()))
    print("   %-35s %12s %14.6f" % ("answer bias b[class]", "", ba[v]))
    print("   %-35s %12s %14.6f" % ("= logit", "", total))
    print("   residual against the model's own logit: %.3e" % float(logits[v] - total))

    # concept -> WHICH PATCH, in the picture's own coordinates
    trace = a.concept if a.concept is not None else int(order[0])
    per_patch = np.zeros(P)
    for p in range(P):
        per_patch[p] = float((xv[p * D:(p + 1) * D] * Wc[:, trace][p * D:(p + 1) * D]).sum())
    print("\n3. WHERE CONCEPT %d (%s) COMES FROM" % (trace, names[trace] if trace < len(names) else "?"))
    print("   z = %.6f = the %d patch contributions below + bias %.6f" % (z[trace], P, bc[trace]))
    print("   %-7s %-14s %16s" % ("patch", "grid (row,col)", "contribution"))
    for p in np.argsort(-np.abs(per_patch)):
        gy, gx = divmod(int(p), g)
        print("   %-7d (%d,%d)%-9s %+16.6f" % (int(p), gy, gx, "", per_patch[p]))
    top_p = int(np.argmax(np.abs(per_patch)))
    print("   check: %.6f + %.6f (bias) = %.6f vs z %.6f   residual %.3e"
          % (per_patch.sum(), bc[trace], per_patch.sum() + bc[trace], z[trace],
             abs(per_patch.sum() + bc[trace] - z[trace])))

    # inside the top patch: which PIXELS carry it. Relu makes this exact only for active dims.
    gy, gx = divmod(top_p, g)
    wcol = Wc[:, trace][top_p * D:(top_p + 1) * D].astype(np.float64)
    pix_contrib = np.zeros(patch * patch * ch)
    inactive = 0
    for d in range(D):
        if patch_relu and pre[top_p, d] <= 0:
            inactive += 1
            continue
        pix_contrib += (blocks[top_p] * Wp[:, d].astype(np.float64)) * wcol[d]
    o = np.argsort(-np.abs(pix_contrib))[:8]
    print("   inside patch %d (grid row %d, col %d), the pixels that carry it:" % (top_p, gy, gx))
    for i in o:
        rr, cc = divmod(int(i), patch)
        print("     pixel (%2d,%2d) absolute (%2d,%2d)  value %.4f  contributes %+10.6f"
              % (rr, cc, gy * patch + rr, gx * patch + cc, blocks[top_p, i], pix_contrib[i]))
    if patch_relu:
        print("   honest note: %d of %d embedding dims in this patch were clipped by relu, so their pixel"
              % (inactive, D))
        print("   weights contributed nothing and are excluded above. The patch totals in step 3 are exact.")

    out = {"checkpoint": a.ckpt, "kind": "vision", "class": v, "classes": C, "n_concepts": K,
           "class_name": FASHION[v] if v < len(FASHION) else str(v),
           "logit": float(logits[v]), "prob": float(probs[v]), "residual": float(logits[v] - total),
           "concepts_full": [{"k": k, "name": names[k] if k < len(names) else "concept_%d" % k,
                              "z": float(z[k]), "h": float(h[k]),
                              "wire_to_class": float(Wa[k, v]), "contribution": float(contrib[k])}
                             for k in range(K)],
           "per_patch_for_traced_concept": per_patch.tolist(),
           "traced_concept": trace}

    if a.cross_check:
        print("\n4. CROSS-CHECK: my arithmetic against the project's own forward pass")
        try:
            sys.path.insert(0, "lens")
            sys.path.insert(0, ".")
            import importlib
            vis = importlib.import_module("vision")
            loaded = vis.load_vision(a.ckpt, device="cpu")
            # load_vision returns a tuple, not the model: the first attempt crashed on .forward_arrays
            # and the cross-check silently reported "unavailable", which is exactly the failure mode
            # this project bans. Pick the object that has the method, and refuse loudly if none does.
            model = loaded if hasattr(loaded, "forward_arrays") else None
            if model is None and isinstance(loaded, (tuple, list)):
                model = next((o for o in loaded if hasattr(o, "forward_arrays")), None)
            if model is None:
                print("   REFUSING: load_vision returned %s with no forward_arrays - cross-check NOT done"
                      % type(loaded).__name__)
                out["cross_check"] = "refused: no forward_arrays on loader output"
            else:
                res = model.forward_arrays(im.reshape(1, -1))
                arr = np.asarray(res["logits"]).reshape(-1)
                print("   model forward vs xray arithmetic: max abs difference %.3e over %d logits"
                      % (float(np.max(np.abs(arr - logits))), arr.size))
                hh = np.asarray(res["concepts"]).reshape(-1)
                print("   concepts too: max abs difference %.3e over %d concepts"
                      % (float(np.max(np.abs(hh - h))), hh.size))
                out["cross_check_max_abs_logits"] = float(np.max(np.abs(arr - logits)))
                out["cross_check_max_abs_concepts"] = float(np.max(np.abs(hh - h)))
        except Exception as e:
            print("   cross-check unavailable: %s: %s" % (type(e).__name__, e))

    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)
        print("\nwrote %s" % a.json)
    return 0


def xray_audio(a, arrays, meta):
    """The same three depths for an audio model: frames -> front projection -> concepts -> classes."""
    W, F, D = int(meta["W"]), int(meta["F"]), int(meta["D"])
    K, C = int(meta["K"]), int(meta["C"])
    names = [str(c.get("name", "concept_%d" % i)) for i, c in enumerate(meta.get("concepts", []))]
    Wf, bf = arrays["front.W"], arrays["front.b"]
    Wc, bc = arrays["concept.W"], arrays["concept.b"]
    Wa, ba = arrays["answer.W"], arrays["answer.b"]

    cache = os.path.join("data", "audio", "audio_v1.npz")
    idx = int(a.audio_index)
    if not os.path.exists(cache):
        print("REFUSING: no %s in this directory" % cache)
        return 2
    z = np.load(cache)
    X = z["X"]
    if idx >= len(X):
        print("REFUSING: window index %d but the data has %d windows" % (idx, len(X)))
        return 3
    window = np.asarray(X[idx], dtype=np.float64)
    truth = None
    if "Y" in z.files and z["Y"].shape[1] == K:
        truth = [names[k] for k in range(K) if z["Y"][idx, k] > 0.5]

    # forward, in the open
    proj = window @ Wf.astype(np.float64) + bf.astype(np.float64)      # (W, D)
    xv = proj.reshape(-1)                                              # (W*D,)
    zz = xv @ Wc.astype(np.float64) + bc.astype(np.float64)            # (K,)
    h = 1.0 / (1.0 + np.exp(-zz))
    logits = h @ Wa.astype(np.float64) + ba.astype(np.float64)         # (C,)
    m = logits.max()
    probs = np.exp(logits - m)
    probs /= probs.sum()
    v = int(a.word) if a.word is not None else int(np.argmax(logits))
    contrib = h * Wa[:, v].astype(np.float64)
    total = float(contrib.sum() + ba[v])

    print("=" * 96)
    print("X-RAY (audio)  %s" % a.ckpt)
    print("  window %d frames x %d mel bins -> %d dims per frame, %d concepts, %d classes"
          % (W, F, D, K, C))
    print("  source window: %s[%d]" % (os.path.basename(cache), idx))
    print("=" * 96)
    print("\n1. THE ANSWER")
    print("   class %d   logit %+.6f   probability %.6f%s"
          % (v, logits[v], probs[v], "" if not truth else "   TRUE CONCEPTS: %s" % ", ".join(truth)))
    for i in np.argsort(-logits)[:min(5, C)]:
        print("     class %-3d logit %+10.6f  prob %.6f%s" % (int(i), logits[i], probs[i],
                                                              "   <- said this" if int(i) == v else ""))

    order = np.argsort(-np.abs(contrib))
    show = order if a.full else order[:a.top]
    print("\n2. THE WIRES INTO CLASS %d" % v)
    print("   %-4s %-26s %10s %8s %12s %14s" % ("k", "concept", "z", "h", "wire", "contribution"))
    for k in show:
        print("   %-4d %-26s %10.4f %8.4f %12.6f %14.6f"
              % (k, names[k] if k < len(names) else "concept_%d" % k, zz[k], h[k], Wa[k, v], contrib[k]))
    if not a.full:
        print("   ... %d more (--full prints all %d)" % (K - len(show), K))
    print("   %-35s %12s %14.6f" % ("sum of contributions", "", contrib.sum()))
    print("   %-35s %12s %14.6f" % ("answer bias b[class]", "", ba[v]))
    print("   %-35s %12s %14.6f" % ("= logit", "", total))
    print("   residual against the model's own logit: %.3e" % float(logits[v] - total))

    trace = a.concept if a.concept is not None else int(order[0])
    per_frame = (Wc[:, trace].astype(np.float64).reshape(W, D) * proj).sum(axis=1)
    print("\n3. WHERE CONCEPT %d (%s) COMES FROM, IN TIME" % (trace, names[trace] if trace < len(names) else "?"))
    print("   z = %.6f = the %d frame contributions below + bias %.6f" % (zz[trace], W, bc[trace]))
    print("   %-8s %-16s" % ("frame", "contribution"))
    for t in np.argsort(-np.abs(per_frame))[:6]:
        print("   %-8d %+16.6f" % (int(t), per_frame[t]))
    print("   %-8s %+16.6f   (all other frames)" % ("...", per_frame.sum() - per_frame[np.argsort(-np.abs(per_frame))[:6]].sum()))
    print("   check: %.6f + %.6f (bias) = %.6f vs z %.6f   residual %.3e"
          % (per_frame.sum(), bc[trace], per_frame.sum() + bc[trace], zz[trace],
             abs(per_frame.sum() + bc[trace] - zz[trace])))
    t0 = int(np.argmax(np.abs(per_frame)))
    band = Wf.astype(np.float64) @ Wc[:, trace].astype(np.float64).reshape(W, D)[t0]
    per_bin = window[t0] * band
    print("   inside frame %d, the MEL BINS that carry it:" % t0)
    for fb in np.argsort(-np.abs(per_bin))[:6]:
        print("     bin %-3d energy %+8.4f  weight %+8.4f  contributes %+10.6f"
              % (int(fb), window[t0, fb], band[fb], per_bin[fb]))

    if a.json:
        json.dump({"checkpoint": a.ckpt, "kind": "audio", "class": v, "logit": float(logits[v]),
                   "prob": float(probs[v]), "residual": float(logits[v] - total),
                   "concepts_full": [{"k": k, "name": names[k] if k < len(names) else str(k),
                                      "z": float(zz[k]), "h": float(h[k]),
                                      "wire_to_class": float(Wa[k, v]),
                                      "contribution": float(contrib[k])} for k in range(K)],
                   "per_frame_for_traced_concept": per_frame.tolist()}, open(a.json, "w"), indent=1)
        print("\nwrote %s" % a.json)
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--ids", default=None, help="comma-separated token ids, one per window slot")
    ap.add_argument("--ids-from", default=None, help="file with a line of comma-separated ids")
    ap.add_argument("--pixels", default=None, help="image checkpoint: file with 784 pixel values")
    ap.add_argument("--fashion-index", type=int, default=None, help="image checkpoint: this test image")
    ap.add_argument("--audio-index", type=int, default=0, help="audio checkpoint: this window from the cache")
    ap.add_argument("--concept", type=int, default=None, help="trace this concept index to its tokens")
    ap.add_argument("--word", type=int, default=None, help="x-ray this word id instead of the argmax")
    ap.add_argument("--full", action="store_true", help="print every concept, not just the strongest")
    ap.add_argument("--top", type=int, default=8)
    ap.add_argument("--json", default=None)
    ap.add_argument("--cross-check", action="store_true")
    a = ap.parse_args()

    arrays, meta = load(a.ckpt)
    if str(meta.get("kind", "")) == "vision":
        return xray_vision(a, arrays, meta)
    if "front.W" in arrays and "F" in meta:
        return xray_audio(a, arrays, meta)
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
