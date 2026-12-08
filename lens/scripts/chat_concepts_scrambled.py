"""SCRAMBLED-LABEL CONTROL for the concept layer. ONE knob: the token sets behind the 26 concept
slots are permuted among the slots, so every slot keeps its name and its support but no longer means
what its name says.

WHY. lam_concept 0.6 costs 3.46 points for full concept honesty on three seeds (55.56 +-0.27 against a
59.02 control). That number says nothing about WHERE the cost comes from. Either matching the real
concepts is expensive, or merely carrying the extra loss term is expensive whatever it is asked to
match. This module answers that by leaving the loss term, the weight, the architecture, the data and
the seeds exactly as they are and destroying only the meaning of the targets.

The permutation is seeded (20261205) and this module REFUSES to run if the draw turns out to be the
identity, because an identity permutation would silently reproduce the arm it is meant to control.
"""
import numpy as np
import chat_concepts_wide as _base

SEED = 20261205

def build(vocab, ids, train_mask, min_support=0.005, windows=None):
    cs, spec = _base.build(vocab, ids, train_mask, min_support=min_support, windows=windows)
    n = len(cs)
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(n)
    if n and all(int(i) == int(p) for i, p in enumerate(perm)):
        raise SystemExit("REFUSING: the permutation came out as the identity, which is not a control")
    if any(int(i) == int(p) for i, p in enumerate(perm)) and n > 1:
        pass  # a partial fixed point is acceptable; the draw is recorded below
    swapped = []
    for i, c in enumerate(cs):
        src = cs[int(perm[i])]
        d = dict(c)
        d["ids"] = src["ids"]            # another concept's tokens
        d["words"] = src.get("words")    # keep the word list consistent with the ids
        swapped.append(d)                # name and support stay with the SLOT
    fixed = sum(1 for i, p in enumerate(perm) if int(i) == int(p))
    print("[scrambled] %d concept slots, %d self-mapped slots, seed %d" % (n, fixed, SEED))
    print("[scrambled] THIS ARM'S LABELS ARE MEANINGLESS BY CONSTRUCTION - accuracy only, no concept audit")
    return swapped, spec
