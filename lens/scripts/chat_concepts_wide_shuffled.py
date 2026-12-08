"""PLANTED FAKE for the concept audit: the same 43 names, each defined by ANOTHER concept's words.

WHY THIS EXISTS. A checker that cannot fail is not a checker. audit_concept_names_v3.py takes its label
definitions from a module precisely so the definitions can be swapped independently of the checkpoint; this
module is the negative control for that. If the audit is honest, scoring the same checkpoint against these
deliberately mismatched definitions must collapse towards chance (AUROC near 0.5) instead of passing at 0.55.
Nothing here trains anything; it only relabels.
"""
import numpy as np
import chat_concepts_wide as _base

PERM_SEED = 20261206


def build(vocab, ids, train_mask, min_support=None, windows=None):
    cs, spec = _base.build(vocab, ids, train_mask, min_support=(0.0005 if min_support is None else min_support), windows=windows)
    rng = np.random.default_rng(PERM_SEED)
    words = [np.asarray(c["ids"]) for c in cs]
    perm = rng.permutation(len(words))
    # keep every name exactly where it was, but feed it a different concept's word list
    for i, c in enumerate(cs):
        c = dict(c)
        c["ids"] = words[perm[i]]
        c["name"] = cs[i]["name"]   # name kept, words swapped: that is the lie being planted
        cs[i] = c

    return cs, spec
