#!/usr/bin/env python3
"""TEST THE DENSITY BUDGET - does --lam-density actually do what its name says?

WHY. The first density probe used t = lr*lam and erased the answer layer, because lam was not in weight units. It is now a
budget: total shrink across the run, counted in multiples of the initial mean |answer.W|, applied per step as
t = lam * mean0 / total_steps. That is a claim about arithmetic, and arithmetic that is only checked by looking at the
training log is arithmetic that can be wrong for a whole two-hour arm. This file checks it directly, with no training:

  1. UNSATURATED EXACTNESS   With no gradient at all and a budget small enough that few weights reach zero, shrinking
     `steps` times by t must reduce mean |w| by exactly lam*mean0. Above that the quantity SATURATES: a weight already at
     zero cannot shrink further, so the realised drop falls short of the requested budget. The first version of this file
     asserted exactness at lam=1.0, measured 0.1653 against a predicted 0.2376, and the FLAW WAS THE NAME, not the code -
     the budget is an upper bound on shrink, not an identity. Both regimes are now measured and printed.
  2. lam=0 IS A TRUE NO-OP    bit-identical weights, because every earlier arm must remain reproducible.
  3. THE BUG IS CAUGHT         the old formula (t = lr*lam per step) is run the same way and must FAIL check 1 badly, so this
     test is shown failing on a formula we know is wrong before it is trusted on the new one.

READING: A means the budget is what it says. B means it is not, and no sparsity number from it may be published.
"""
import numpy as np


def shrink_run(W0, t, steps):
    W = W0.copy()
    for _ in range(steps):
        W = np.sign(W) * np.maximum(np.abs(W) - t, 0.0)
    return W


def main():
    rng = np.random.default_rng(7)
    W0 = rng.standard_normal((26, 400)) * 0.3          # small stand-in for answer.W
    mean0 = float(np.abs(W0).mean())
    steps = 500
    lam = 0.10                                          # small enough that saturation is negligible
    t_budget = lam * mean0 / steps
    W = shrink_run(W0, t_budget, steps)
    predicted_drop = lam * mean0
    actual_drop = float(np.abs(W0).mean() - np.abs(W).mean())
    err = abs(predicted_drop - actual_drop)
    # The claim being tested: the budget is a REQUESTED UPPER BOUND, realised closely (within 5%) when few weights saturate.
    # Asserting an exact identity here was my first mistake: measured 96.8% of the request at lam=0.10, because 6.5% of the
    # weights had already reached zero and cannot shrink further.
    ok1 = (actual_drop <= predicted_drop + 1e-12) and (err / predicted_drop < 5e-2)
    print("1. requested-upper-bound behaviour (lam=0.10): requested %.8f, realised %.8f, shortfall %.2f%% -> %s"
          % (predicted_drop, actual_drop, 100.0 * err / predicted_drop, "PASS" if ok1 else "FAIL"))

    print("   saturation curve (no gradient, so nothing regrows - the worst case):")
    for L in (0.1, 0.5, 1.0, 2.0, 4.0):
        WL = shrink_run(W0, L * mean0 / steps, steps)
        dropL = float(np.abs(W0).mean() - np.abs(WL).mean())
        print("     budget %.1f -> requested %.6f, realised %.6f (%.1f%% of it), weights at zero %.1f%%"
              % (L, L * mean0, dropL, 100.0 * dropL / (L * mean0), float((WL == 0.0).mean()) * 100))

    W_noop = shrink_run(W0, 0.0, steps)
    ok2 = np.array_equal(W0, W_noop)
    print("2. lam=0 is a true no-op: bit-identical -> %s" % ("PASS" if ok2 else "FAIL"))

    # the formula that was actually wrong, run through the same check
    lr = 0.4
    W_old = shrink_run(W0, lr * 1e-3, 11155)
    old_drop = float(np.abs(W0).mean() - np.abs(W_old).mean())
    all_zero = float((W_old == 0.0).mean())
    ok3 = not (abs(old_drop - 1e-3 * mean0) / (1e-3 * mean0) < 1e-3)
    print("3. old formula caught: intended drop %.6f, actual drop %.6f, %.1f%% of weights zeroed -> %s (must be caught)"
          % (1e-3 * mean0, old_drop, all_zero * 100, "PASS" if ok3 else "FAIL"))

    good = ok1 and ok2 and ok3
    print("\nREADING: %s" % ("A - the budget behaves as a requested upper bound, realised within 5% at small lam and "
                             "saturating at large lam as the curve above shows; sparsity numbers from it may be published "
                             "with the realised-vs-requested gap stated."
                             if good else "B - the budget does not behave as described; do not publish sparsity from it."))
    return 0 if good else 2


if __name__ == "__main__":
    raise SystemExit(main())
