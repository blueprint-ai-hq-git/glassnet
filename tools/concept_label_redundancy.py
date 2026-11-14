#!/usr/bin/env python3
"""Are the 14 concept LABELS separable from each other? Labels only, no model, no training.

The label audit named `symmetry` and `vertical_edges` as tracking other features better than their own. This checks whether the
two NAMES overlap in the data, which would make the neurons' behaviour correct and the label set wrong.
"""
import os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from glassnet.concepts import load, NAMES, DESC

Ctr, Cte, lo, hi = load(os.path.join(ROOT, "data"))
C = np.concatenate([Ctr, Cte]).astype(np.float64)
print("labels: %s  per-concept original range [%.3f, %.3f]" % (C.shape, float(np.min(lo)), float(np.max(hi))))

print("\n=== prevalence (share of images where the label is positive) ===")
prev = C.mean(axis=0)
for n, p in sorted(zip(NAMES, prev), key=lambda t: t[1]):
    flag = "" if 0.15 <= p <= 0.85 else "   <-- OUTSIDE 0.15-0.85"
    print("  %-18s %.3f%s" % (n, p, flag))

print("\n=== the strongest label-to-label correlations ===")
Z = (C - C.mean(0)) / (C.std(0) + 1e-12)
corr = (Z.T @ Z) / len(C)
pairs = []
for i in range(len(NAMES)):
    for j in range(i + 1, len(NAMES)):
        pairs.append((abs(corr[i, j]), corr[i, j], NAMES[i], NAMES[j]))
pairs.sort(reverse=True)
for a, s, n1, n2 in pairs[:8]:
    print("  %-18s ~ %-18s  corr %+.3f" % (n1, n2, s))

print("\n=== the two concepts the audit called mislabeled: what do their labels correlate with? ===")
for target in ("symmetry", "vertical_edges"):
    i = NAMES.index(target)
    order = np.argsort(-np.abs(corr[i]))
    print("  %s (prevalence %.3f):" % (target, prev[i]))
    for j in order[:4]:
        if j == i:
            print("     own label            %+.3f" % corr[i, j])
        else:
            print("     %-18s %+.3f" % (NAMES[j], corr[i, j]))

n80 = sum(1 for a, s, n1, n2 in pairs if a > 0.80)
n50 = sum(1 for a, s, n1, n2 in pairs if a > 0.50)
print("\npairs with |corr| > 0.80: %d   > 0.50: %d" % (n80, n50))
print("P1 some prevalence outside 0.15-0.85      -> %s (%d labels)" % ("HOLDS" if any((prev < 0.15) | (prev > 0.85)) else "FAILED", int(((prev < 0.15) | (prev > 0.85)).sum())))
s_i, v_i = NAMES.index("symmetry"), NAMES.index("vertical_edges")
p2 = abs(corr[s_i, NAMES.index("quad_UL_ink")]) >= 0.50 and abs(corr[v_i, NAMES.index("wide_shape")]) >= 0.50
print("P2 the audit's named cross-pairs are >= 0.50     -> %s (symmetry~quad_UL_ink %+.3f, vertical_edges~wide_shape %+.3f)"
      % ("HOLDS" if p2 else "FAILED", corr[s_i, NAMES.index("quad_UL_ink")], corr[v_i, NAMES.index("wide_shape")]))
print("P3 at least two pairs with |corr| > 0.80        -> %s (%d)" % ("HOLDS" if n80 >= 2 else "FAILED", n80))
