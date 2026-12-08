#!/usr/bin/env python3
"""TEST THE MASS-TARGETED PROJECTION - does it keep the FEWEST wires that carry the asked-for share, and honour its clamps?

Checks, all on synthetic matrices so the answer is known independently:
  1. MASS REACHED, OR THE CAP IS BINDING
                         every word's kept weights cover at least the requested share of its total |w|, UNLESS that word needs
                         more wires than the cap allows - in which case it keeps exactly the cap. The first version of this test
                         demanded the share unconditionally and failed at 0.77 coverage; the cap was doing its job and the claim
                         was wrong, not the code.
  2. MINIMALITY          for each word, k-1 wires would NOT reach the share (so it is the fewest, not just enough)
  3. CLAMPS              floor and cap are respected, including a cap smaller than the natural k
  4. EMPTY COLUMN        a word whose weights are all zero keeps zero wires and is not counted as a failure
  5. NEGATIVE CONTROL    a deliberately wrong version (keep the SMALLEST) must fail check 1, proving the test can fail
"""
import os
import sys

import numpy as np

# the project root is three levels up: lens/scripts/test_mass_wiring.py -> lens -> ROOT
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from lens.mass_wiring import keep_counts, project


def covered(W, counts):
    A = np.abs(W)
    out = []
    for v in range(W.shape[1]):
        k = counts[v]
        if k == 0:
            out.append(1.0 if A[:, v].sum() == 0 else 0.0)
            continue
        idx = np.argpartition(-A[:, v], k - 1)[:k]
        out.append(float(A[idx, v].sum() / max(A[:, v].sum(), 1e-12)))
    return np.array(out)


def main():
    rng = np.random.default_rng(5)
    W = np.abs(rng.standard_normal((20, 50))) ** 2          # skewed, like trained weights
    mass, floor, cap = 0.9, 1, 8
    _, counts = project(W, mass=mass, floor=floor, cap=cap)
    cov = covered(W, counts)
    capped = counts == cap
    ok1 = bool(((cov >= mass - 1e-12) | capped).all())
    print("1. mass reached, or cap binding: %d of %d words capped; min coverage %.4f overall, %.4f among uncapped -> %s"
          % (int(capped.sum()), W.shape[1], cov.min(), cov[~capped].min() if (~capped).any() else float('nan'),
             "PASS" if ok1 else "FAIL"))

    ok2 = True
    for v in range(W.shape[1]):
        k = counts[v]
        if k <= floor or k == 0:
            continue
        idx = np.argpartition(-np.abs(W[:, v]), k - 2)[:k - 1]
        under = np.abs(W[idx, v]).sum() / np.abs(W[:, v]).sum()
        if under >= mass:
            ok2 = False
            print("   word %d: %d wires would already cover %.3f" % (v, k - 1, under))
            break
    print("2. minimality: k-1 wires never reach the share -> %s" % ("PASS" if ok2 else "FAIL"))

    ok3 = bool((counts <= cap).all() and (counts[counts > 0] >= floor).all())
    print("3. clamps honoured: max %d (cap %d), min %d (floor %d) -> %s" % (counts.max(), cap, counts[counts > 0].min(), floor, "PASS" if ok3 else "FAIL"))

    W2 = W.copy(); W2[:, 0] = 0.0
    _, c2 = project(W2, mass=mass, floor=floor, cap=cap)
    ok4 = c2[0] == 0
    print("4. all-zero word keeps zero wires -> %s" % ("PASS" if ok4 else "FAIL"))

    # negative control: keep the smallest weights instead of the largest
    bad = np.zeros(W.shape[1], dtype=int)
    badcov = []
    for v in range(W.shape[1]):
        k = counts[v]
        idx = np.argsort(np.abs(W[:, v]))[:k]
        badcov.append(np.abs(W[idx, v]).sum() / np.abs(W[:, v]).sum())
    ok5 = not (np.array(badcov) >= mass - 1e-12).all()
    print("5. negative control (keep the smallest) is caught: min coverage %.4f -> %s"
          % (min(badcov), "PASS" if ok5 else "FAIL"))

    good = ok1 and ok2 and ok3 and ok4 and ok5
    print("\nREADING: %s" % ("A - the projection keeps the fewest wires that carry the requested share, and stops at the cap when the share "
                             "cannot be reached within it."
                             if good else "B - the projection is wrong; no arm may use it."))
    return 0 if good else 2


if __name__ == "__main__":
    raise SystemExit(main())
