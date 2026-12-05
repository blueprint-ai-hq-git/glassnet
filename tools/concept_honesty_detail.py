import os
"""Which concept fails its own honesty audit, and is it one we invented to widen the layer?

The doctrine is: a concept that cannot be label-honest is DROPPED, never forced. So the per-concept audit matters more than the pass count - "20 of 21" hides WHICH one, and if
the failing concept is one of the three formulas added to reach 21 units, the widening bought a dishonest neuron.

AUROC of each concept neuron against its OWN formula, plus firing rate, rounded the same way as the audit.
"""
import sys, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT); sys.path.insert(0, ROOT + "/lens/scripts")
from lens.vision import load_vision
from train_image import load_fashion

CK = sys.argv[1] if len(sys.argv) > 1 else ROOT + "/lens/runs/image/capadv3_s0_ep24.npz"
_l = load_vision(CK); net = _l[0] if isinstance(_l, tuple) else _l
Xtr, ytr, Xte, yte = load_fashion()
rng = np.random.default_rng(0)
idx = rng.choice(len(Xte), size=4000, replace=False)
X = Xte[idx]
h = net.forward_arrays(X)["concepts"]

NEW = {"has_top_edge_ink", "has_bottom_edge_ink", "has_diagonal_structure"}   # added 2026-11-18 to widen 16 -> 21

def auroc(a, lab):
    pos, neg = a[lab > 0.5], a[lab < 0.5]
    if len(pos) == 0 or len(neg) == 0:
        return None, len(pos), len(neg)
    gt = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    return float(gt) / (len(pos) * len(neg)), len(pos), len(neg)

print("checkpoint %s | %d test images | %d concepts" % (CK.split("/")[-1], len(X), net.K))
print()
print("%-4s %-24s %8s %9s %9s %6s %s" % ("k", "concept", "AUROC", "fires", "truth", "pass", "note"))
rows = []
for k, c in enumerate(net.concepts):
    lab = c.labels(X).astype(np.float64)
    a, npos, nneg = auroc(h[:, k], lab)
    fire = float((h[:, k] > 0.5).mean())
    truth = float(lab.mean())
    ok = a is not None and a >= 0.55 and fire >= 0.02
    rows.append((k, c.name, a, fire, truth, ok, c.name in NEW))
    print("%-4d %-24s %8s %8.1f%% %8.1f%% %6s %s" % (
        k, c.name, ("n/a" if a is None else "%.4f" % a), 100 * fire, 100 * truth,
        "yes" if ok else "NO", "ADDED TODAY" if c.name in NEW else ""))
print()
bad = [r for r in rows if not r[5]]
print("failing concepts: %d of %d" % (len(bad), len(rows)))
for r in bad:
    print("  FAILED %-24s AUROC %s fires %.2f%% truth %.2f%%%s" % (
        r[1], ("n/a" if r[2] is None else "%.4f" % r[2]), 100 * r[3], 100 * r[4],
        "  <- one of the three added today" if r[6] else ""))
print()
added = [r for r in rows if r[6]]
print("the three added today: %s" % ", ".join("%s AUROC %s" % (r[1], ("n/a" if r[2] is None else "%.4f" % r[2])) for r in added))
