#!/usr/bin/env python3
"""tools/consolidate_rules.py - collapse threshold variants that share the same concept triple.

Measured first (2026-11-12): rules that share a 3-concept wiring are NOT duplicates. They have different input weights and
different biases - e.g. rules 1/13/18/21 on concepts (0,2,10) have biases +0.29 / -0.02 / -1.18 / -0.62 - so each implements a
different THRESHOLD on the same three concepts. That still costs a human reading time, and the question is what it would cost to
collapse each group to its strongest member.

For each wiring group the strongest member (largest answer-row norm) keeps its row; the others have their answer rows zeroed,
which removes them from the answer entirely. Accuracy is re-measured per group so the cost is attributable, not aggregate.
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from glassnet import data as gdata

CLASSES = 10


def sig(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60, 60)))


def main(ckpt):
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    d = np.load(ckpt, allow_pickle=True)
    Wh, bh = d["concept.W"], d["concept.b"]
    Wr, br = d["rules.W"], d["rules.b"]
    Wa, ba = d["answer.W"], d["answer.b"]
    center = float(d["center_rules"]) if "center_rules" in d.files else 0.0
    keep = np.ones(Wr.shape[1])
    pj = os.path.join(os.path.dirname(ckpt), "pruned_%s.json" % os.path.basename(ckpt).replace(".npz", ""))
    if os.path.exists(pj):
        keep[np.array(json.load(open(pj))["removed"])] = 0.0
    Xtr, ytr, Xte, yte = gdata.load(os.path.join(root, "data"))
    Xte = Xte.reshape(len(Xte), -1).astype(np.float32)
    H = sig(Xte @ Wh + bh)
    R = (sig(H @ Wr + br) - 0.5 * center) * keep

    groups = {}
    for j in np.where(keep > 0)[0]:
        key = tuple(sorted(np.argsort(-np.abs(Wr[:, j]))[:3].tolist()))
        groups.setdefault(key, []).append(int(j))
    multi = {k: v for k, v in groups.items() if len(v) > 1}

    Wa2 = Wa.copy()
    acc0 = 100.0 * float(((R @ Wa2 + ba).argmax(1) == yte).mean())
    print("checkpoint %s   rules kept %d   distinct wirings %d   test accuracy %.2f%%"
          % (os.path.basename(ckpt), int(keep.sum()), len(groups), acc0))
    print("\ncollapsing each shared wiring to its strongest member:")
    total = 0
    for key, js in sorted(multi.items()):
        strongest = max(js, key=lambda j: float(np.linalg.norm(Wa[j])))
        before = 100.0 * float(((R @ Wa2 + ba).argmax(1) == yte).mean())
        for j in js:
            if j != strongest:
                Wa2[j] = 0.0
        after = 100.0 * float(((R @ Wa2 + ba).argmax(1) == yte).mean())
        total += len(js) - 1
        print("   concepts %-12s rules %-16s keep #%-3d -> %+.2f points" % (str(key), str(js), strongest, after - before))
    acc1 = 100.0 * float(((R @ Wa2 + ba).argmax(1) == yte).mean())
    print("\nrules removed: %d   rules left to read: %d" % (total, int(keep.sum()) - total))
    print("test accuracy %.2f%% -> %.2f%%   (change %+.2f points)" % (acc0, acc1, acc1 - acc0))
    out = os.path.join(os.path.dirname(ckpt), "consolidated_%s.json" % os.path.basename(ckpt).replace(".npz", ""))
    json.dump({"ckpt": ckpt, "dropped": total, "kept": int(keep.sum()) - total,
               "acc_before": acc0, "acc_after": acc1}, open(out, "w"), indent=1)
    print("[wrote] %s" % out)


if __name__ == "__main__":
    for ck in sys.argv[1:]:
        main(ck)
        print()
