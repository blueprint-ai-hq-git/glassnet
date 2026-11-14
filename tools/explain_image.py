#!/usr/bin/env python3
"""tools/explain_image.py - the Phase 2 explain() for the readable Fashion-MNIST model.

Prints, for a real image: the predicted class, the rules that fired hardest FOR that class, the 3 concepts each of those rules
is wired to (by name), whether each concept actually matched its own label on this image, and what switching the strongest
concept off would do to the answer. Also measures, over the whole test set, how often switching one concept off changes the
prediction - because an explanation that is never load-bearing is decoration.

Usage: explain_image.py <checkpoint.npz> [n_images] [--pruned]
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from glassnet import data as gdata
from glassnet import concept_pool as cpool

CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]


def sig(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60, 60)))


def main():
    ckpt = sys.argv[1]
    n_show = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    pruned = "--pruned" in sys.argv
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    mc = os.environ.get("GLASSNET_CONCEPTS_META", os.path.join(root, "data", "concepts_sel12.json"))
    meta = json.load(open(mc))
    names, desc = meta["names"], meta["desc"]

    d = np.load(ckpt, allow_pickle=True)
    Wh, bh = d["concept.W"], d["concept.b"]
    Wr, br = d["rules.W"], d["rules.b"]
    Wa, ba = d["answer.W"], d["answer.b"]
    center = float(d["center_rules"]) if "center_rules" in d.files else 0.0
    linear = float(d["rule_linear"]) if "rule_linear" in d.files else 0.0

    keep = np.ones(Wr.shape[1])
    pj = os.environ.get("GLASSNET_PRUNE_MASK") or os.path.join(
        os.path.dirname(ckpt), "pruned_%s.json" % os.path.basename(ckpt).replace(".npz", ""))
    if pruned and os.path.exists(pj):
        drop = json.load(open(pj))["removed"]
        keep[drop] = 0.0

    Xtr, ytr, Xte, yte = gdata.load(os.path.join(root, "data"))
    Xte = Xte.reshape(len(Xte), -1).astype(np.float32)
    raw, _ = cpool.compute_pool(Xte)
    sel = [list(cpool.DESC.keys()).index(nm) for nm in names]
    labels, _, _ = cpool.normalise(raw[:, sel])

    def parts(X):
        z = X @ Wh + bh
        h = sig(z)
        r = (((h @ Wr + br) if linear > 0.5 else sig(h @ Wr + br)) - 0.5 * center) * keep
        return h, z, r, r @ Wa + ba

    h, z, r, logits = parts(Xte)
    pred = logits.argmax(1)
    acc = 100.0 * float((pred == yte).mean())
    print("checkpoint %s%s   rules kept %d   test accuracy %.2f%%"
          % (os.path.basename(ckpt), "  (pruned)" if pruned and keep.sum() < len(keep) else "",
             int(keep.sum()), acc))

    for i in range(n_show):
        k = int(pred[i])
        contrib = r[i] * Wa[:, k]                     # exactly linear in the rule firing
        order = np.argsort(-contrib)
        print("\n" + "=" * 78)
        print("image %d: predicted %s (score %+.3f, logit %.2f)   truth: %s   %s"
              % (i, CLASSES[k], contrib.sum() + ba[k], logits[i, k], CLASSES[yte[i]],
                 "CORRECT" if pred[i] == yte[i] else "WRONG"))
        print("-" * 78)
        shown = 0
        for j in order:
            if keep[j] == 0 or contrib[j] <= 0.02 or shown == 2:
                continue
            shown += 1
            wired = np.argsort(-np.abs(Wr[:, j]))[:3]
            conds = []
            for cidx in wired:
                conds.append("%s=%.2f%s" % (names[cidx], h[i, cidx],
                                            "" if abs(h[i, cidx] - labels[i, cidx]) < 0.34 else " (label %.2f)" % labels[i, cidx]))
            print("  I said %s partly because of RULE #%d: fires %.2f -> pushes %s %+.3f"
                  % (CLASSES[k], j, r[i, j], CLASSES[k], contrib[j]))
            print("     when: %s" % "  AND  ".join(conds))
        topc = int(np.argmax(np.abs(Wr[:, order[0]])))
        off = Xte[i:i + 1].copy()
        h2, _, r2, lg2 = parts(off)
        # switch the top concept off by forcing its activation to 0 everywhere downstream
        W2 = Wr.copy(); W2[topc, :] = 0.0
        r3 = (((h2 @ W2 + br) if linear > 0.5 else sig(h2 @ W2 + br)) - 0.5 * center) * keep
        lg3 = r3 @ Wa + ba
        print("  if %r were switched off: %s -> %s" % (names[topc], CLASSES[int(lg2[0].argmax())],
                                                       CLASSES[int(lg3[0].argmax())]))

    # causal load-bearing check over the whole test set
    print("\n" + "=" * 78)
    changed_total = 0
    for cidx in range(len(names)):
        W2 = Wr.copy(); W2[cidx, :] = 0.0
        rr = (((h @ W2 + br) if linear > 0.5 else sig(h @ W2 + br)) - 0.5 * center) * keep
        pr = (rr @ Wa + ba).argmax(1)
        changed = 100.0 * float((pr != pred).mean())
        changed_total += changed
        print("  switching off %-16s changes the predicted class on %5.2f%% of test images" % (names[cidx], changed))
    print("  mean %.2f%%   (an explanation that never changes anything is decoration)" % (changed_total / len(names)))


if __name__ == "__main__":
    main()
