#!/usr/bin/env python3
"""Is the answer layer actually TIED to the concepts? A structural check, not a claim.

With TIED=1 every rule's answer row is by construction the sum of its wired concepts' output rows, so the whole (R, V) answer
matrix must lie in a space of dimension at most C (the number of concepts). An untied model has no such limit. This tool
measures the rank of the saved answer matrix and compares it to C, and it checks that rules sharing the same concept pair
have identical rows - both are properties a reader can verify without trusting the training code.
"""
import os, sys, json
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "lens", "scripts"))

def rank_of(A, tol=1e-6):
    s = np.linalg.svd(A, compute_uv=False)
    return int((s > tol * max(s[0], 1e-12)).sum()), s

def report(path, tag):
    d = np.load(path, allow_pickle=True)
    Ar = np.asarray(d["Ar"], dtype=np.float64)
    Wr = np.asarray(d["Wr"], dtype=np.float64)
    names = [str(x) for x in d["names"]]
    r, s = rank_of(Ar)
    print("%-10s %s" % (tag, os.path.basename(path)))
    print("   rules %d   concepts %d   answer matrix %s   numerical rank %d" % (Ar.shape[0], len(names), Ar.shape, r))
    print("   singular values (first 8): %s" % ", ".join("%.4f" % x for x in s[:8]))
    # rules with the same wire set must have identical rows under a tie
    wires = {}
    for i in range(Wr.shape[1]):
        w = tuple(sorted(int(j) for j in np.where(np.abs(Wr[:, i]) > 1e-12)[0]))
        wires.setdefault(w, []).append(i)
    dup = {w: idx for w, idx in wires.items() if len(idx) > 1}
    worst = 0.0
    for w, idx in dup.items():
        base = Ar[idx[0]]
        for other in idx[1:]:
            worst = max(worst, float(np.abs(Ar[other] - base).max()))
    print("   rules sharing an identical concept pair: %d groups   max abs row difference within a group: %.3e"
          % (len(dup), worst))
    return r, len(names)

def main():
    paths = sys.argv[1:] or [os.path.join(ROOT, "lens", "runs", "rules_tied_s0.npz"),
                             os.path.join(ROOT, "lens", "runs", "rules_facetsel.npz")]
    for p in paths:
        if os.path.exists(p):
            report(p, "TIED" if "tied" in os.path.basename(p) else "UNTIED")
        else:
            print("missing:", p)

if __name__ == "__main__":
    main()
