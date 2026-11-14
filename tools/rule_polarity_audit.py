#!/usr/bin/env python3
"""Does the rule-plausibility metric respect the SIGN of a rule's weights?

tools/phase2_reaudit.py measures P(A and B) / (P(A) P(B)) for each rule's two strongest concepts, ignoring polarity. A rule with
weights (+A, -B) means "A high AND B low", so P(A and B) below chance is EXPECTED for it, not evidence of an implausible rule.
This recomputes plausibility with the rule's own polarity and reports both numbers side by side.
"""
import os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
import glassnet.concepts as gcon
import glassnet.data as gdata

CKPT = sys.argv[1]
NAMES = [n.strip() for n in os.environ.get("GLASSNET_CONCEPT_NAMES", "").split(",") if n.strip()]
d = np.load(CKPT, allow_pickle=True)
Wh = d["concept.W"]; Wr = d["rules.W"]
Xtr, ytr, Xte, yte = gdata.load(ROOT)
Xte = Xte.reshape(len(Xte), -1).astype(np.float32)
N = 4000
X, C = Xte[:N], gcon.compute_selected(Xte[:N], NAMES)[0]
lab = (C > np.median(C, axis=0)).astype(np.float64)   # same binarisation as the audit

def lift(a, b):
    pa, pb = max(a.mean(), 1e-6), max(b.mean(), 1e-6)
    return float((a * b).mean()) / (pa * pb)

naive, pol = [], []
same_sign = 0
rows = []
for r in range(Wr.shape[1]):
    w = np.argsort(-np.abs(Wr[:, r]))[:2]
    s0, s1 = Wr[w[0], r], Wr[w[1], r]
    a = lab[:, w[0]]
    b = lab[:, w[1]]
    bn = b if s1 > 0 else 1.0 - b        # polarity-corrected partner
    if (s0 > 0) == (s1 > 0):
        same_sign += 1
    naive.append(lift(a, b)); pol.append(lift(a, bn))
    rows.append((r, NAMES[w[0]], s0, NAMES[w[1]], s1, lift(a, b), lift(a, bn)))

naive = np.asarray(naive); pol = np.asarray(pol)
print("rules: %d   same-signed top-2 weights: %d   opposite-signed: %d" % (Wr.shape[1], same_sign, Wr.shape[1] - same_sign))
print("\n                          median   rules below 1.0")
print("as the audit measures it  %.2f     %d of %d" % (np.median(naive), int((naive < 1.0).sum()), len(naive)))
print("with the rule's polarity  %.2f     %d of %d" % (np.median(pol), int((pol < 1.0).sum()), len(pol)))
print("\nthe 8 lowest naive-lift rules, with their polarity-corrected value:")
for r, n0, s0, n1, s1, ln, lp in sorted(rows, key=lambda t: t[5])[:8]:
    print("  rule %-2d  %-16s %+.2f  %-16s %+.2f   naive %.2f -> polarity %.2f" % (r, n0, s0, n1, s1, ln, lp))
print("\nP1 opposite-signed >= 15    -> %s (%d)" % ("HOLDS" if (Wr.shape[1]-same_sign) >= 15 else "FAILED", Wr.shape[1]-same_sign))
print("P2 corrected median > 1.00  -> %s (%.2f) and implausible below 10 -> %s (%d)"
      % ("HOLDS" if np.median(pol) > 1.0 else "FAILED", np.median(pol),
         "HOLDS" if (pol < 1.0).sum() < 10 else "FAILED", int((pol < 1.0).sum())))
ss = [x for x in rows if (x[2] > 0) == (x[4] > 0)]
if ss:
    good = sum(1 for x in ss if x[5] >= 1.0)
    print("P3 same-signed rules with lift >= 1.0 -> %s (%d of %d)" % ("HOLDS" if good * 2 > len(ss) else "FAILED", good, len(ss)))
