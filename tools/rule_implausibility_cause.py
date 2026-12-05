#!/usr/bin/env python3
"""Is the "implausible rules" finding actually a "second weight is noise" finding?

Hypothesis: the 18 of 32 rules whose concepts co-occur less than chance are mostly SINGLE-concept rules whose second weight is
near zero. If the rule does not depend on concept B, there is no reason for A and B to co-occur, so lift < 1 is expected and the
rule is not implausible - it is simply a 1-concept rule wearing a 3-connection costume.
"""
import os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); os.chdir(ROOT)
import glassnet.concepts as gcon
import glassnet.data as gdata
NAMES = [n.strip() for n in os.environ.get("GLASSNET_CONCEPT_NAMES", "").split(",") if n.strip()]
d = np.load(sys.argv[1], allow_pickle=True)
Wr = d["rules.W"]
Xtr, ytr, Xte, yte = gdata.load(ROOT)
Xte = Xte.reshape(len(Xte), -1).astype(np.float32)
N = 4000
C = gcon.compute_selected(Xte[:N], NAMES)[0]
lab = (C > np.median(C, axis=0)).astype(np.float64)

def lift(a, b):
    return float((a*b).mean()) / (max(a.mean(), 1e-6) * max(b.mean(), 1e-6))

rows = []
for r in range(Wr.shape[1]):
    w = np.argsort(-np.abs(Wr[:, r]))[:2]
    s0, s1 = Wr[w[0], r], Wr[w[1], r]
    b = lab[:, w[1]] if s1 > 0 else 1.0 - lab[:, w[1]]
    rows.append((abs(s1), lift(lab[:, w[0]], lab[:, w[1]]), lift(lab[:, w[0]], b)))

rows = np.asarray(rows)
a2, naive, pol = rows[:, 0], rows[:, 1], rows[:, 2]
print("correlation between |second weight| and naive lift      : %+.3f" % np.corrcoef(a2, naive)[0, 1])
print("correlation between |second weight| and polarity lift    : %+.3f" % np.corrcoef(a2, pol)[0, 1])
for lo, hi, name in ((0.0, 0.10, "second weight < 0.10"), (0.10, 0.40, "0.10 - 0.40"), (0.40, 9.9, "> 0.40")):
    m = (a2 >= lo) & (a2 < hi)
    if m.sum():
        print("  %-22s n=%-3d naive lift median %.2f   polarity lift median %.2f   below 1.0: %d of %d"
              % (name, int(m.sum()), np.median(naive[m]), np.median(pol[m]), int((pol[m] < 1.0).sum()), int(m.sum())))
print("\nrules with |second weight| < 0.10: %d of %d" % (int((a2 < 0.10).sum()), len(a2)))
print("of those, how many are 'implausible' (polarity lift < 1.0): %d"
      % int(((a2 < 0.10) & (pol < 1.0)).sum()))
print("of the 18 implausible rules, how many have |second weight| < 0.10: %d"
      % int(((pol < 1.0) & (a2 < 0.10)).sum()))
