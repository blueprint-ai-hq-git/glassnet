#!/usr/bin/env python3
"""tools/prune_rules.py - remove inert rules from a trained readable model and re-measure honestly.

The 48-rule honest arm had 13.0 of 48 dead rules and a median per-rule ablation of +0.07 points. A dead rule is not free for a
readable model: it is a sentence a human has to read that changes nothing. This removes a rule COMPLETELY (its incoming weights
in rules.W AND its outgoing row in answer.W, so neither its bias nor its answer weights survive) and re-measures test accuracy.

Removal is judged on the TRAIN split; the test split is only used for the final number. A rule is removed if removing it costs
less than TOL accuracy points on a held-out slice of train, judged greedily in order of measured harm (least harmful first) so
interactions between removals are re-measured after every removal rather than assumed.
"""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from glassnet import data as gdata
from glassnet import concept_pool as cpool

TOL = float(os.environ.get("PRUNE_TOL", "0.05"))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NAMES_JSON = os.environ.get("GLASSNET_CONCEPTS_META", os.path.join(ROOT, "data", "concepts_sel12.json"))


def sig(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60, 60)))


def main(ckpt):
    d = np.load(ckpt, allow_pickle=True)
    Wh, bh = d["concept.W"], d["concept.b"]
    Wr, br = d["rules.W"], d["rules.b"]
    Wa, ba = d["answer.W"], d["answer.b"]
    recorded = 100.0 * float(d["post_prune_acc"])
    center = float(d["center_rules"]) if "center_rules" in d.files else 0.0
    linear = float(d["rule_linear"]) if "rule_linear" in d.files else 0.0
    Xtr, ytr, Xte, yte = gdata.load(os.path.join(ROOT, "data"))
    Xtr = Xtr.reshape(len(Xtr), -1).astype(np.float32)
    Xte = Xte.reshape(len(Xte), -1).astype(np.float32)

    def predict(X, keep):
        H = sig(X @ Wh + bh)
        R = ((H @ Wr + br) if linear > 0.5 else sig(H @ Wr + br)) - 0.5 * center
        R = R * keep                     # keep is a 0/1 mask over rules: a removed rule contributes nothing
        return (R @ Wa + ba).argmax(axis=1)

    n_val = 10000
    Xv, yv = Xtr[-n_val:], ytr[-n_val:]
    fit_X, fit_y = Xtr[:-n_val], ytr[:-n_val]

    full = 100.0 * float((predict(Xv, np.ones(Wr.shape[1])) == yv).mean())
    print("checkpoint %s   rules %d   recorded post_prune_acc %.2f%%   train-slice accuracy %.2f%%"
          % (os.path.basename(ckpt), Wr.shape[1], recorded, full))
    print("test accuracy BEFORE pruning: %.2f%%" % (100.0 * float((predict(Xte, np.ones(Wr.shape[1])) == yte).mean())))

    # --keep_coverage: never remove the last rule that reads some concept. Measured 2026-11-12: after ordinary rule pruning the
    # least influential concepts are the ones whose readers were all deleted, and "no reader left" is a sub-cause no training-time
    # penalty can repair after the fact.
    COVER = "--keep_coverage" in sys.argv
    keep = np.ones(Wr.shape[1])
    removed = []
    protected = set()          # rules that must stay because they are the last reader of some concept
    while True:
        base = 100.0 * float((predict(Xv, keep) == yv).mean())
        harms = []
        for r in range(Wr.shape[1]):
            if keep[r] == 0 or r in protected:
                continue
            k2 = keep.copy(); k2[r] = 0.0
            harms.append((100.0 * float((predict(Xv, k2) == yv).mean()) - base, r))
        # sort DESCENDING: the candidate we want first is the LEAST harmful one. Sorting ascending made the loop inspect the
        # most damaging rule every time and break immediately, so the tool reported "removed 0 of 48" on models where 33 of 48
        # rules were individually removable - a self-inflicted null that looked like a finding.
        harms.sort(reverse=True)
        if not harms or harms[0][0] < -TOL:
            break
        delta, r = harms[0]
        if COVER:
            k2 = keep.copy(); k2[r] = 0.0
            alive = np.abs(Wr[:, k2 > 0]).sum(axis=1)          # total edge weight each concept keeps
            if (alive <= 1e-12).any():                          # this rule is the only reader of some concept
                harmed = [int(c) for c in np.where(alive <= 1e-12)[0]]
                print("   protecting rule #%d: last reader of concept index %s" % (r, harmed))
                protected.add(r)
                continue                    # skip THIS rule only; the other prunable rules are still pruned
        keep[r] = 0.0
        removed.append((r, delta))
    acc_after = 100.0 * float((predict(Xte, keep) == yte).mean())
    print("\nremoved %d of %d rules (each cost less than %.2f train points to delete)"
          % (len(removed), Wr.shape[1], TOL))
    print("test accuracy AFTER  pruning: %.2f%%   (change %+.2f points)" % (acc_after, acc_after - (100.0 * float((predict(Xte, np.ones(Wr.shape[1])) == yte).mean()))))
    names = json.load(open(NAMES_JSON))["names"] if os.path.exists(NAMES_JSON) else []
    print("removed rule indices: %s" % [r for r, _ in removed])
    print("rules a human must read now: %d" % int(keep.sum()))
    # the mode belongs in the filename: an earlier version wrote the same path for both prune modes, so a coverage-aware run
    # silently replaced the ordinary prune mask for that seed (no checkpoint was touched, but a result file was). Both are now
    # kept side by side.
    _suffix = "_cover" if COVER else ""
    out = os.path.join(os.path.dirname(ckpt), "pruned_%s%s.json" % (os.path.basename(ckpt).replace(".npz", ""), _suffix))
    json.dump({"ckpt": ckpt, "removed": [r for r, _ in removed], "delta": [dd for _, dd in removed],
               "kept": int(keep.sum()), "acc_after": acc_after, "tol": TOL}, open(out, "w"), indent=1)
    print("[wrote] %s" % out)


if __name__ == "__main__":
    for ck in sys.argv[1:]:
        main(ck)
        print()
