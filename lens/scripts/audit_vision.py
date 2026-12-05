#!/usr/bin/env python3
"""audit_vision.py - label-honesty audit with bootstrap confidence intervals, for an IMAGE checkpoint.

Permanent form of the script that produced the 2026-12-05 image audit: 21 concepts, 21 over the 0.55 bar, 20 of
those surviving resampling, with `has_horizontal_edges` not established at AUROC 0.690, CI [0.510, 0.882].

For every named concept it measures whether the neuron fires when the concept's OWN declared formula says it
should (AUROC), then how much of that survives resampling of the test images. A concept whose interval straddles
the bar is reported as NOT established rather than as a pass.

    python3 lens/scripts/audit_vision.py --ckpt models/readable_image_val60_s0_ep46_v2.npz
    python3 lens/scripts/audit_vision.py --ckpt <file.npz> --images 2000 --resamples 400 --json out.json

It never downloads anything: no checkpoint or no data means a one-line refusal, not a traceback.

NOTE ON ITS HISTORY, because it matters: the first version of this file was produced by patching a scratch
script, shipped with an absolute home path (the publish gate refused it, correctly), then shipped again with a
reference to an undefined variable so it crashed on every input. It is rewritten here in one piece and tested in
both directions - refusal without a checkpoint, and the full audit with one - before being published.
"""
import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "lens"))

BAR = 0.55


def auroc(score, tgt):
    """Rank-based AUROC of one concept's activations against its declared target."""
    score = np.asarray(score, float)
    tgt = np.asarray(tgt, bool)
    n1 = int(tgt.sum())
    n0 = int((~tgt).sum())
    if n1 == 0 or n0 == 0:
        return None
    order = np.argsort(score)
    ranks = np.empty(len(score))
    ranks[order] = np.arange(1, len(score) + 1)
    return float((ranks[tgt].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(ROOT, "models", "readable_image_val60_s0_ep46_v2.npz"))
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "fashion_mnist_cache.npz"))
    ap.add_argument("--images", type=int, default=2000)
    ap.add_argument("--resamples", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()

    if not os.path.exists(a.ckpt):
        print("REFUSING: no checkpoint at %s\n  pass --ckpt <file.npz>; this tool downloads nothing." % a.ckpt)
        return 2
    if not os.path.exists(a.data):
        print("REFUSING: no image data at %s\n  pass --data <cache.npz>; this tool downloads nothing." % a.data)
        return 2

    import lens.vision as V

    loaded = V.load_vision(a.ckpt, device="cpu")
    net = loaded if hasattr(loaded, "forward_arrays") else None
    if net is None and isinstance(loaded, (tuple, list)):
        net = next((o for o in loaded if hasattr(o, "forward_arrays")), None)
    if net is None:
        print("REFUSING: the loader returned %s with no forward_arrays in it" % type(loaded).__name__)
        return 2

    d = np.load(a.data)
    if "X_test" not in d.files or "y_test" not in d.files:
        print("REFUSING: %s carries %s, expected X_test and y_test" % (a.data, list(d.files)))
        return 2
    X = np.asarray(d["X_test"][:a.images], dtype=np.float32)
    y = np.asarray(d["y_test"][:a.images])

    out = net.forward_arrays(X)
    h = np.asarray(out["concepts"])
    pred = np.asarray(out["logits"]).argmax(1)
    print("checkpoint : %s" % os.path.basename(a.ckpt))
    print("images     : %d, accuracy %.4f, %d concepts" % (len(X), float((pred == y).mean()), h.shape[1]))

    rng = np.random.default_rng(a.seed)
    rows = []
    for i, c in enumerate(net.concepts):
        tg = np.asarray(c.labels(X), bool)
        point = auroc(h[:, i], tg)
        if point is None:
            rows.append({"name": c.name, "auroc": None, "lo": None, "hi": None,
                         "pass_bar": False, "robust": False})
            continue
        vals = []
        for _ in range(a.resamples):
            idx = rng.integers(0, len(h), len(h))      # ONE draw for score and label together
            v = auroc(h[idx, i], tg[idx])
            if v is not None:
                vals.append(v)
        lo, hi = (float(v) for v in np.percentile(vals, [2.5, 97.5]))
        rows.append({"name": c.name, "auroc": point, "lo": lo, "hi": hi,
                     "pass_bar": bool(point > BAR), "robust": bool(lo > BAR)})

    good = [r for r in rows if r["auroc"] is not None]
    print("\nconcepts measured %d | over the %.2f bar %d | survive resampling %d"
          % (len(good), BAR, sum(r["pass_bar"] for r in good), sum(r["robust"] for r in good)))
    print("\nweakest five:")
    for r in sorted(good, key=lambda r: r["auroc"])[:5]:
        print("  %-28s AUROC %.3f  CI [%.3f, %.3f]%s"
              % (r["name"], r["auroc"], r["lo"], r["hi"], "" if r["robust"] else "   <- NOT established"))
    print("\nstrongest three:")
    for r in sorted(good, key=lambda r: -r["auroc"])[:3]:
        print("  %-28s AUROC %.3f  CI [%.3f, %.3f]" % (r["name"], r["auroc"], r["lo"], r["hi"]))

    if a.json:
        json.dump({"checkpoint": os.path.basename(a.ckpt), "images": len(X), "bar": BAR,
                   "resamples": a.resamples, "concepts": rows}, open(a.json, "w"), indent=1)
        print("wrote %s" % a.json)
    return 0


if __name__ == "__main__":
    sys.exit(main())
