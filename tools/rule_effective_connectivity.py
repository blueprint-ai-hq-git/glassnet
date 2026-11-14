#!/usr/bin/env python3
"""Are the rules REALLY 3-concept rules? The spans say yes; the weights may say no.

The readable architecture claims every rule reads 2-3 named concepts, which is what makes explain() honest. The audit counts
non-zero weights (spans) as connections, but a rule whose kept weights are (+0.83, +0.02, -0.01) effectively reads ONE concept:
two of its three "connections" contribute nothing a human could mention. This measures the EFFECTIVE connectivity, which is the
number that matters for a readable claim.
"""
import os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); os.chdir(ROOT)
NAMES = [n.strip() for n in os.environ.get("GLASSNET_CONCEPT_NAMES", "").split(",") if n.strip()]
CKPT = sys.argv[1]
Wr = np.load(CKPT, allow_pickle=True)["rules.W"]
R, K = Wr.shape[1], Wr.shape[0]
A = np.abs(Wr)
print("checkpoint %s: %d rules x %d concepts" % (os.path.basename(CKPT), R, K))

nz = (A > 0).sum(axis=0)
print("\nnonzero (kept) weights per rule: min %d  median %d  max %d  -- the advertised '2-3 concepts'" %
      (nz.min(), int(np.median(nz)), nz.max()))

for thr in (0.10, 0.25, 0.50):
    eff = (A > thr).sum(axis=0)
    print("effective concepts per rule at |w| > %.2f: median %d   rules with <=1: %d of %d   with 0: %d"
          % (thr, int(np.median(eff)), int((eff <= 1).sum()), R, int((eff == 0).sum())))

print("\nshare of each rule's total |weight| carried by its top concept:")
share = A.max(axis=0) / np.maximum(A.sum(axis=0), 1e-9)
print("  median %.2f   rules above 0.90: %d of %d   above 0.99: %d of %d"
      % (np.median(share), int((share > 0.90).sum()), R, int((share > 0.99).sum()), R))

dups = {}
for r in range(R):
    key = tuple(np.round(Wr[:, r], 3))
    dups.setdefault(key, []).append(r)
dupe_groups = [v for v in dups.values() if len(v) > 1]
print("\nduplicate rules (identical weight vectors): %d group(s), covering %d of %d rules"
      % (len(dupe_groups), sum(len(g) for g in dupe_groups), R))
for g in dupe_groups[:4]:
    print("   rules %s" % g)

print("\nexample rules, strongest first (concept, weight):")
order = np.argsort(-A.max(axis=0))
for r in order[:6]:
    w = np.argsort(-A[:, r])[:3]
    print("  rule %-2d  %s" % (r, ", ".join("%s %+.2f" % (NAMES[j] if NAMES else j, Wr[j, r]) for j in w)))
