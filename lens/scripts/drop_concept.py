#!/usr/bin/env python3
"""drop_concept.py - delete one named concept from a trained model and measure what actually changes.

WHY. The image audit named a concept that is not established (`has_horizontal_edges`, AUROC 0.690, CI [0.510,
0.882]). A concept that cannot be read honestly is dead weight: it adds a name a person might trust and cannot
verify. Since the model is plain arithmetic, it can be REMOVED - zero its input column and its output row - and
the cost measured instead of guessed. That is the whole claim of this project applied to its own defects.

    python3 lens/scripts/drop_concept.py --ckpt <file.npz> --concept has_horizontal_edges
    python3 lens/scripts/drop_concept.py --ckpt <file.npz> --concept has_horizontal_edges --json out.json

It changes NOTHING on disk: the edit happens in memory, the measurements are printed, and the tool says plainly
that saving a modified checkpoint is a separate decision.
"""
import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "lens"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "fashion_mnist_cache.npz"))
    ap.add_argument("--concept", required=True, help="concept name, as the checkpoint declares it")
    ap.add_argument("--images", type=int, default=2000)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()

    if not os.path.exists(a.ckpt):
        print("REFUSING: no checkpoint at %s" % a.ckpt)
        return 2
    if not os.path.exists(a.data):
        print("REFUSING: no image data at %s (pass --data)" % a.data)
        return 2

    import lens.vision as V

    loaded = V.load_vision(a.ckpt, device="cpu")
    net = loaded if hasattr(loaded, "forward_arrays") else None
    if net is None and isinstance(loaded, (tuple, list)):
        net = next((o for o in loaded if hasattr(o, "forward_arrays")), None)
    if net is None:
        print("REFUSING: loader returned %s with no forward_arrays" % type(loaded).__name__)
        return 2

    names = [c.name for c in net.concepts]
    if a.concept not in names:
        print("REFUSING: %r is not one of this model's concepts" % a.concept)
        print("  it has: %s" % ", ".join(names))
        return 2
    k = names.index(a.concept)

    d = np.load(a.data)
    X = np.asarray(d["X_test"][:a.images], dtype=np.float32)
    y = np.asarray(d["y_test"][:a.images])

    before = np.asarray(net.forward_arrays(X)["logits"]).argmax(1)
    acc_before = float((before == y).mean())

    # ---- the deletion: the concept can no longer receive input and can no longer vote
    w_in = net.concept.W.data.copy()
    w_out = net.answer.W.data.copy()
    net.concept.W.data[:, k] = 0.0
    net.answer.W.data[k, :] = 0.0
    after = np.asarray(net.forward_arrays(X)["logits"]).argmax(1)
    acc_after = float((after == y).mean())

    flipped = int((before != after).sum())
    became_wrong = int(((before == y) & (after != y)).sum())
    became_right = int(((before != y) & (after == y)).sum())

    print("checkpoint        : %s" % os.path.basename(a.ckpt))
    print("concept removed   : %d (%s)" % (k, a.concept))
    print("images            : %d" % len(X))
    print("accuracy before   : %.4f" % acc_before)
    print("accuracy after    : %.4f   (%+.4f)" % (acc_after, acc_after - acc_before))
    print("predictions changed: %d of %d (%.2f%%)" % (flipped, len(X), 100.0 * flipped / len(X)))
    print("  became wrong     : %d" % became_wrong)
    print("  became right     : %d" % became_right)
    print("\nnothing was written to disk: the edit lives in memory only.")
    print("VERDICT: %s" % ("the concept carries no measurable weight - removing it costs nothing"
                           if abs(acc_after - acc_before) < 0.005
                           else "removing it costs %.2f accuracy points" % (100 * (acc_before - acc_after))))

    if a.json:
        json.dump({"checkpoint": os.path.basename(a.ckpt), "concept": a.concept,
                   "images": len(X), "acc_before": acc_before, "acc_after": acc_after,
                   "flipped": flipped, "became_wrong": became_wrong, "became_right": became_right,
                   "w_in_sum_before": float(np.abs(w_in[:, k]).sum()),
                   "w_out_sum_before": float(np.abs(w_out[k, :]).sum())},
                  open(a.json, "w"), indent=1)
        print("wrote %s" % a.json)
    return 0


if __name__ == "__main__":
    sys.exit(main())
