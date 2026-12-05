import os

import sys, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT); sys.path.insert(0, ROOT + "/lens/scripts")
from lens.vision import load_vision
from train_image import load_fashion
Xtr, ytr, Xte, yte = load_fashion()
rng = np.random.default_rng(0)
idx = rng.choice(len(Xte), size=4000, replace=False)
X = Xte[idx]

def auroc(a, lab):
    pos, neg = a[lab > 0.5], a[lab < 0.5]
    if len(pos) == 0 or len(neg) == 0:
        return None
    gt = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    return float(gt) / (len(pos) * len(neg))

print("%-6s %8s %10s %s" % ("seed", "pass", "centre_AUROC", "failing concepts"))
counts = {}
for s in range(8):
    ck = ROOT + "/lens/runs/image/capadv3_s%d_ep24.npz" % s
    try:
        _l = load_vision(ck); net = _l[0] if isinstance(_l, tuple) else _l
    except Exception as e:
        print("%-6d LOAD FAILED %s" % (s, e)); continue
    h = net.forward_arrays(X)["concepts"]
    bad = []
    centre = None
    for k, c in enumerate(net.concepts):
        lab = c.labels(X).astype(np.float64)
        a = auroc(h[:, k], lab)
        fire = float((h[:, k] > 0.5).mean())
        ok = a is not None and a >= 0.55 and fire >= 0.02
        if c.name == "centre_heavier":
            centre = a
        if not ok:
            bad.append("%s(%.2f)" % (c.name, a if a is not None else float("nan")))
    for b in [x.split("(")[0] for x in bad]:
        counts[b] = counts.get(b, 0) + 1
    print("%-6d %5d/%d %9s  %s" % (s, net.K - len(bad), net.K, ("%.4f" % centre) if centre is not None else "n/a", ", ".join(bad) if bad else "none"))
print()
print("failures counted across the 8 seeds:")
for k, v in sorted(counts.items(), key=lambda t: -t[1]):
    print("  %-24s in %d of 8 seeds" % (k, v))
