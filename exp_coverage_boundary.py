"""IS A BOUNDARY EXAMPLE WORTH MORE THAN A RANDOM ONE? Structure-aware coverage against brute volume.

Today measured the price of a mechanism: about 1,600 random examples of tens-column carries buy 91.4% transfer
(lens/runs/COVERAGE-CURVE.out), and a 4x wider model does not reduce that price (lens/runs/COVERAGE-VS-SIZE.out). So the only
remaining lever on the data side is not MORE examples but BETTER-CHOSEN ones.

THE IDEA. The hundreds digit in this task has exactly one cause: a carry out of the tens column. That carry itself has two
possible causes:
  (i)  the tens digits sum to 9 and the UNITS carry supplies the last unit   (45 + 55 = 100, 4+5=9, units 5+5=10)
  (ii) the tens digits already sum to 10 or more on their own                (60 + 50 = 110, 47 + 85 = 132)
A random sample of tens-carry pairs is mostly case (ii), because it is far more common. Case (i) is the example that shows the
CAUSAL CHAIN - the carry moving from one column into the next. If mechanisms are learned from examples that exhibit them, the
causal-chain examples should be worth several random ones.

ARMS (identical net, 24,000 steps, base set 2,000 no-carry + 2,000 units-carry in every arm):
  random   400 tens-carry pairs, uniformly sampled
  boundary 400 causal-boundary pairs (case i only)
  random   100
  boundary 100
TEST: 500 held-out tens-carry pairs of BOTH kinds, never trained.

PREDICTIONS, WRITTEN BEFORE RUNNING:
  P1  every arm improves with more examples (monotone), replicating the coverage slope
  P2  boundary beats random at the SAME count, by at least 15 points at N=400
  P3  boundary with 100 examples matches or beats random with 400 - a 4x data-efficiency win from choosing better examples
FALSIFIER: if boundary and random are within 5 points at N=400, example CHOICE does not matter, only volume does, and the data
budget must be spent on quantity alone.
"""
import json
import os
import time

import numpy as np

import exp_trace_carry as etc


def sample_boundary(n, rng):
    """Case (i): tens digits sum to exactly 9 and the units carry supplies the final unit - the causal chain example."""
    out, guard = [], 0
    while len(out) < n and guard < n * 800:
        guard += 1
        a, b = int(rng.integers(0, 100)), int(rng.integers(0, 100))
        u = (a % 10 + b % 10) >= 10
        if not u:
            continue
        if (a // 10 + b // 10) != 9:
            continue
        r = a + b
        if etc.klass(a, b) != 3:
            continue
        out.append((a, b, [(r // 100) % 10, (r // 10) % 10, r % 10], (r // 100) % 10))
    if len(out) < n:
        raise RuntimeError("could only build %d boundary pairs of %d asked" % (len(out), n))
    return out


def run(name, kind, n, he1, he2, he3):
    rng = np.random.default_rng(7000 + n)
    tr = etc.sample(1, 2000, rng) + etc.sample(2, 2000, rng)
    tr += (sample_boundary(n, rng) if kind == "boundary" else etc.sample(3, n, rng))
    net = etc.Net(3)
    t0 = time.time()
    etc.train(net, tr)
    a1, a2, a3 = net.acc(he1), net.acc(he2), net.acc(he3)
    print("  %-8s %5d : trained %5.1f/%5.1f%%   UNSEEN tens-carry %5.1f%%   %.0fs"
          % (kind, n, 100 * a1, 100 * a2, 100 * a3, time.time() - t0), flush=True)
    return {"arm": name, "kind": kind, "n": n, "no_carry": a1, "units_carry": a2, "tens_unseen": a3}


def main():
    print("=== BOUNDARY EXAMPLES vs RANDOM EXAMPLES %s ===" % time.strftime("%Y-%m-%d %H:%M:%S"))
    rng = np.random.default_rng(1234)
    he1, he2, he3 = etc.sample(1, 500, rng), etc.sample(2, 500, rng), etc.sample(3, 500, rng)
    b = sample_boundary(5, np.random.default_rng(1))
    print("boundary example: %d+%d=%d   (tens %d+%d=9, units %d+%d carries)"
          % (b[0][0], b[0][1], b[0][0] + b[0][1], b[0][0] // 10, b[0][1] // 10, b[0][0] % 10, b[0][1] % 10))
    print()
    rows = [run("random400", "random", 400, he1, he2, he3),
            run("boundary400", "boundary", 400, he1, he2, he3),
            run("random100", "random", 100, he1, he2, he3),
            run("boundary100", "boundary", 100, he1, he2, he3)]
    print()
    r = {x["arm"]: x["tens_unseen"] for x in rows}
    print("=== VERDICT ===")
    g400 = r["boundary400"] - r["random400"]
    g100 = r["boundary100"] - r["random100"]
    p1 = r["boundary400"] >= r["boundary100"] and r["random400"] >= r["random100"]
    p2 = g400 >= 0.15
    p3 = r["boundary100"] >= r["random400"]
    print("  random   100 %5.1f%% -> 400 %5.1f%%" % (100 * r["random100"], 100 * r["random400"]))
    print("  boundary 100 %5.1f%% -> 400 %5.1f%%" % (100 * r["boundary100"], 100 * r["boundary400"]))
    print("  P1 monotone in count              : %s" % ("MET" if p1 else "NOT MET"))
    print("  P2 boundary beats random by >=15  : %s  (%+.1f pts at 400, %+.1f at 100)" % ("MET" if p2 else "NOT MET", 100 * g400, 100 * g100))
    print("  P3 boundary 100 >= random 400     : %s  (%.1f%% vs %.1f%%)" % ("MET" if p3 else "NOT MET", 100 * r["boundary100"], 100 * r["random400"]))
    print()
    # VERDICT LOGIC FIXED (fifth of the day): the old branch printed "EXAMPLE CHOICE MATTERS ... 0.20x the transfer" on a gap
    # of -46.8 points, because it only tested |gap| < 0.05 and never looked at the SIGN. A conclusion must carry its direction.
    if abs(g400) < 0.05:
        print("  NO EFFECT: boundary and random are within 5 points at N=400, so example choice does not matter and the data "
              "budget goes to quantity alone.")
    elif g400 > 0:
        print("  CHOICE HELPS: boundary examples beat random by %+.1f points at equal count." % (100 * g400))
    else:
        print("  CHOICE HURTS: boundary examples are %+.1f points WORSE than random at equal count, and %+.1f worse at N=100. "
              "Curating for the causal example taught a narrow slice and the held-out set is drawn from the NATURAL "
              "distribution, which is mostly the other case." % (100 * g400, 100 * g100))
        print("  THE RULE: coverage must MATCH THE TEST DISTRIBUTION. An example that illustrates a mechanism perfectly is still "
              "a bad training example if it comes from a slice the test will not be drawn from.")
    os.makedirs("lens/runs", exist_ok=True)
    with open("lens/runs/COVERAGE-BOUNDARY.json", "w") as f:
        json.dump({"rows": rows, "steps": etc.STEPS, "predictions": {"P1": p1, "P2": p2, "P3": p3}}, f, indent=1)
    print("\nsaved lens/runs/COVERAGE-BOUNDARY.json")


if __name__ == "__main__":
    main()
