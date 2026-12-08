#!/usr/bin/env python3
"""TEST THE HARD TOP-m PROJECTION - does it keep exactly m wires per word, and the RIGHT m?

WHY. The shrink budget could not promise a wire count: a 2-epoch probe at budget 2.0 reached 53% zero weights, but the same
budget spread over a 30-epoch arm reached only 2.23% by epoch 7, because the gradient regrows faster than 1.04e-06 per step
can remove. A projection is different in kind: after each update only the m largest |w| in a word's column survive, so
m wires per word is true at every step. That claim is testable without training and is tested here:

  1. EXACT COUNT        every word has exactly m non-zero wires
  2. CORRECT SELECTION  the survivors are the m largest by |w|, compared against an independent argsort
  3. IDEMPOTENT         projecting an already-projected matrix changes nothing
  4. m >= rows          a no-op, because nothing can be removed
  5. NEGATIVE CONTROL   a deliberately wrong projection (keep the SMALLEST) must fail check 2, so this test is shown failing
                        on a known-bad implementation before it is trusted on the good one.
"""
import numpy as np


def project(W, m):
    if m <= 0 or W.shape[0] <= m:
        return W.copy()
    keep = np.argpartition(-np.abs(W), m - 1, axis=0)[:m, :]
    mask = np.zeros_like(W, dtype=bool)
    np.put_along_axis(mask, keep, True, axis=0)
    return np.where(mask, W, 0.0)


def project_wrong(W, m):
    """keeps the SMALLEST magnitudes - the negative control"""
    keep = np.argpartition(np.abs(W), m - 1, axis=0)[:m, :]
    mask = np.zeros_like(W, dtype=bool)
    np.put_along_axis(mask, keep, True, axis=0)
    return np.where(mask, W, 0.0)


def main():
    rng = np.random.default_rng(11)
    W = rng.standard_normal((42, 300)) * 2.0
    m = 10

    Pp = project(W, m)
    counts = (Pp != 0).sum(axis=0)
    ok1 = bool((counts == m).all())
    print("1. exact count: every word has %d wires -> %s (min %d, max %d)"
          % (m, "PASS" if ok1 else "FAIL", counts.min(), counts.max()))

    ref = np.sort(np.abs(W), axis=0)[-m:, :]                     # the m largest magnitudes, independently
    got = np.sort(np.abs(Pp), axis=0)[-m:, :]
    ok2 = np.allclose(ref, got)
    print("2. correct selection: survivors are the m largest |w| -> %s (max difference %.3e)"
          % ("PASS" if ok2 else "FAIL", float(np.abs(ref - got).max())))

    ok3 = np.array_equal(project(Pp, m), Pp)
    print("3. idempotent: projecting twice changes nothing -> %s" % ("PASS" if ok3 else "FAIL"))

    ok4 = np.array_equal(project(W, 42), W)
    print("4. m >= rows is a no-op -> %s" % ("PASS" if ok4 else "FAIL"))

    Pw = project_wrong(W, m)
    refw = np.sort(np.abs(W), axis=0)[-m:, :]
    gotw = np.sort(np.abs(Pw), axis=0)[-m:, :]
    ok5 = not np.allclose(refw, gotw)
    print("5. negative control (keep the smallest) is caught -> %s" % ("PASS" if ok5 else "FAIL"))

    good = ok1 and ok2 and ok3 and ok4 and ok5
    print("\nREADING: %s" % ("A - the projection keeps exactly m wires per word and keeps the right ones."
                             if good else "B - the projection is wrong; no sparsity claim may use it."))
    return 0 if good else 2


if __name__ == "__main__":
    raise SystemExit(main())
