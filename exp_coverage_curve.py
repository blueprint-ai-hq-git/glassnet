"""HOW MANY EXAMPLES OF A MECHANISM DOES IT TAKE BEFORE IT TRANSFERS? The price of coverage, in examples.

The three falsified ideas (lens/runs/COVERAGE-NOT-CLEVERNESS write-up) left one conclusion: a model learns a mechanism only
from examples that exhibit it. That makes "how much coverage" a budget question with a number attached, which is what data
generation needs.

TRAIN: no-carry pairs + units-carry pairs + N TENS-CARRY pairs.
TEST:  held-out TENS-CARRY pairs, never trained.
N = 0, 25, 100, 400, 1600.

PREDICTION, WRITTEN BEFORE RUNNING: the curve is a THRESHOLD, not a slope - 0% at N=0 and N=25, then a jump somewhere
between 100 and 400, near-complete by N=1600. Mechanisms in a small network are learned as a discrete capability once enough
examples of the pattern are present, not gradually per example.
FALSIFIER: if accuracy rises smoothly with N with no jump (every step within 10 points of the last), the threshold reading is
wrong and coverage cost is linear in examples - equally useful, different conclusion.
"""
import json
import os
import time

import numpy as np

from exp_trace_carry import Net, klass, sample, train, xp

NS = [0, 25, 100, 400, 1600]
BASE = 2000
N_TEST = 500
STEPS = int(os.environ.get("COVER_STEPS", "24000"))


def rows_for(n_tens, rng):
    tr = sample(1, BASE, rng) + sample(2, BASE, rng)
    if n_tens:
        tr = tr + sample(3, n_tens, rng)
    return tr


def main():
    print("=== COVERAGE CURVE: how many examples of the mechanism before it transfers? %s ==="
          % time.strftime("%Y-%m-%d %H:%M:%S"))
    print("fixed budget: %d steps, base set %d no-carry + %d units-carry, varying only the tens-carry count"
          % (STEPS, BASE, BASE))
    print()
    rng = np.random.default_rng(1234)
    he3 = sample(3, N_TEST, rng)
    he1, he2 = sample(1, N_TEST, rng), sample(2, N_TEST, rng)
    out = []
    for n in NS:
        tr_rng = np.random.default_rng(5000 + n)
        net = Net(3)
        t0 = time.time()
        train(net, rows_for(n, tr_rng))
        a1, a2, a3 = net.acc(he1), net.acc(he2), net.acc(he3)
        print("  tens-carry examples %5d : trained classes %5.1f%%/%5.1f%%   UNSEEN tens-carry %5.1f%%   %.0fs"
              % (n, 100 * a1, 100 * a2, 100 * a3, time.time() - t0), flush=True)
        out.append({"n_tens_examples": n, "acc_no_carry": a1, "acc_units_carry": a2, "acc_tens_unseen": a3})
    print()
    print("=== VERDICT ===")
    accs = [o["acc_tens_unseen"] for o in out]
    for o in out:
        print("  %5d examples -> %.1f%% on held-out tens-carry" % (o["n_tens_examples"], 100 * o["acc_tens_unseen"]))
    jumps = [accs[i + 1] - accs[i] for i in range(len(accs) - 1)]
    biggest = float(max(jumps)) if jumps else 0.0
    if biggest >= 0.50:
        idx = jumps.index(max(jumps))
        print("\n  THRESHOLD CONFIRMED: the largest single step is %+.1f points when going from %d to %d examples. Coverage "
              "behaves like a switch, not a slope." % (100 * biggest, NS[idx], NS[idx + 1]))
    else:
        print("\n  THRESHOLD READING WRONG: no step exceeds 50 points, so coverage cost is closer to a slope than a switch. "
              "Largest step %+.1f points between adjacent counts." % (100 * biggest))
    os.makedirs("lens/runs", exist_ok=True)
    with open("lens/runs/COVERAGE-CURVE.json", "w") as f:
        json.dump({"steps": STEPS, "base_per_class": BASE, "rows": out}, f, indent=1)
    print("\nsaved lens/runs/COVERAGE-CURVE.json")


if __name__ == "__main__":
    main()
