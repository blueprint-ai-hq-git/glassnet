#!/usr/bin/env python3
"""32 rules over how many concepts? If many single-concept rules read the SAME concept, the effective rule count is far below 32."""
import os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); os.chdir(ROOT)
NAMES = [n.strip() for n in os.environ.get("GLASSNET_CONCEPT_NAMES", "").split(",") if n.strip()]
Wr = np.load(sys.argv[1], allow_pickle=True)["rules.W"]
top = np.abs(Wr).argmax(axis=0)
sign = np.sign(Wr[top, np.arange(Wr.shape[1])])
import collections
cnt = collections.Counter(top.tolist())
print("rules: %d   distinct concepts read: %d of %d" % (Wr.shape[1], len(cnt), len(NAMES)))
print("\nrules per concept (how many of the 32 read each concept):")
for c, k in sorted(cnt.items(), key=lambda t: -t[1]):
    which = [r for r in range(Wr.shape[1]) if top[r] == c]
    signs = collections.Counter(sign[r] for r in which)
    print("  %-18s %2d rules   signs: %s" % (NAMES[c] if c < len(NAMES) else c, k,
          ", ".join("%s%d" % ("+" if s > 0 else "-", n) for s, n in signs.items())))
print("\nconcepts with NO rule reading them: %s"
      % (", ".join(NAMES[i] for i in range(len(NAMES)) if i not in cnt) or "none"))
# do same-concept-same-sign rules have near-identical weights on the answer layer?
Wa = np.load(sys.argv[1], allow_pickle=True)["answer.W"]
pairs = 0; identical = 0
for c in cnt:
    idx = [r for r in range(Wr.shape[1]) if top[r] == c]
    for i in range(len(idx)):
        for j in range(i + 1, len(idx)):
            if sign[idx[i]] == sign[idx[j]]:
                pairs += 1
                if np.allclose(Wa[idx[i]], Wa[idx[j]], atol=1e-3):
                    identical += 1
print("same-concept same-sign rule pairs: %d   of which have IDENTICAL answer weights: %d" % (pairs, identical))
