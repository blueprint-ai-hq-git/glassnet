"""DOES A BIGGER MODEL NEED FEWER EXAMPLES TO LEARN A MECHANISM? Capacity against coverage.

Today's coverage curve (lens/runs/COVERAGE-CURVE.out) priced a mechanism at about 1,600 examples for 91.4% transfer at hidden
width 256. And today's capacity test (lens/runs/CAPACITY.out) showed 3.5x more parameters changed language-model held-out loss
by 0.017 - nothing. Those two results are about different questions, and this experiment asks the second one properly:

  does a WIDER model learn a MECHANISM from fewer examples, even though it gains nothing on plain next-token loss?

If yes, capacity is not wasted - it buys sample efficiency, which is exactly the "small model that is smart per parameter"
trade Yahya wants. If no, capacity is irrelevant to learning speed and coverage is the whole story.

GRID: hidden width {128, 512} x tens-carry examples {100, 400, 1600}. Same 24,000-step budget, same base set, same
held-out 500 tens-carry pairs, same seed for data.

PREDICTIONS, WRITTEN BEFORE RUNNING:
  P1  both widths improve monotonically with coverage (the slope replicates at each size)
  P2  the wide model beats the narrow model at EVERY coverage level on unseen transfer
  P3  the gap is largest at LOW coverage (100 examples) - that is where sample efficiency shows up, and it shrinks as
      coverage becomes sufficient
FALSIFIER: if the two widths differ by under 5 points at every coverage level, capacity does not buy mechanism learning at this
scale and the honest conclusion is that width is irrelevant here for the second time today.
"""
import json
import os
import time

import numpy as np

import exp_trace_carry as etc


def run(width, n_tens, he1, he2, he3):
    etc.H = width
    rng = np.random.default_rng(5000 + n_tens)
    tr = etc.sample(1, 2000, rng) + etc.sample(2, 2000, rng)
    if n_tens:
        tr = tr + etc.sample(3, n_tens, rng)
    net = etc.Net(3)
    t0 = time.time()
    etc.train(net, tr)
    a1, a2, a3 = net.acc(he1), net.acc(he2), net.acc(he3)
    npar = 14 * 32 + 6 * 32 * width + width + width * 14 * 3 + 14 * 3
    print("  width %3d  coverage %5d : trained %5.1f/%5.1f%%  UNSEEN tens-carry %5.1f%%  params %s  %.0fs"
          % (width, n_tens, 100 * a1, 100 * a2, 100 * a3, format(npar, ","), time.time() - t0), flush=True)
    return {"width": width, "n_tens": n_tens, "no_carry": a1, "units_carry": a2, "tens_unseen": a3,
            "params": npar, "seconds": time.time() - t0}


def main():
    print("=== CAPACITY vs COVERAGE: does a wider model learn a mechanism from fewer examples? %s ==="
          % time.strftime("%Y-%m-%d %H:%M:%S"))
    rng = np.random.default_rng(1234)
    he1, he2, he3 = etc.sample(1, 500, rng), etc.sample(2, 500, rng), etc.sample(3, 500, rng)
    print("held-out 500 pairs per class; %d steps; base 2000 no-carry + 2000 units-carry" % etc.STEPS)
    print()
    rows = []
    for width in [128, 512]:
        for n in [100, 400, 1600]:
            rows.append(run(width, n, he1, he2, he3))
        print()
    print("=== VERDICT ===")
    narrow = {r["n_tens"]: r["tens_unseen"] for r in rows if r["width"] == 128}
    wide = {r["n_tens"]: r["tens_unseen"] for r in rows if r["width"] == 512}
    for n in [100, 400, 1600]:
        print("  coverage %5d : narrow(128) %5.1f%%   wide(512) %5.1f%%   gap %+.1f pts"
              % (n, 100 * narrow[n], 100 * wide[n], 100 * (wide[n] - narrow[n])))
    p1 = all(narrow[a] <= narrow[b] + 0.02 for a, b in [(100, 400), (400, 1600)]) and \
         all(wide[a] <= wide[b] + 0.02 for a, b in [(100, 400), (400, 1600)])
    p2 = all(wide[n] > narrow[n] for n in [100, 400, 1600])
    gaps = {n: wide[n] - narrow[n] for n in [100, 400, 1600]}
    p3 = gaps[100] >= gaps[1600]
    print()
    print("  P1 monotone in coverage at both widths : %s" % ("MET" if p1 else "NOT MET"))
    print("  P2 wide beats narrow at every level    : %s" % ("MET" if p2 else "NOT MET"))
    print("  P3 gap largest at low coverage         : %s  (%+.1f pts at 100 vs %+.1f at 1600)"
          % ("MET" if p3 else "NOT MET", 100 * gaps[100], 100 * gaps[1600]))
    print()
    # VERDICT LOGIC FIXED 2026-11-25. The previous line keyed off max(gaps), which selected the single POSITIVE gap
    # (+3.0 at coverage 1600) and printed "CAPACITY BUYS SAMPLE EFFICIENCY" while both pre-registered conditions (P2: wide
    # beats narrow at every level, P3: gap largest at low coverage) had failed, and while the largest absolute gap (-8.8)
    # favoured the NARROW model. A conclusion must follow the pre-registered predictions, never the most flattering number.
    best_abs = max(gaps.values(), key=abs)
    if not p2 and not p3 and best_abs < 0.05:
        print("  CAPACITY IS IRRELEVANT HERE: the widths differ by under 5 points everywhere (largest %+.1f). Coverage is the "
              "whole story, for the second time today." % (100 * best_abs))
    elif not p2 and not p3:
        print("  CAPACITY DOES NOT BUY SAMPLE EFFICIENCY: P2 and P3 both failed. The narrow model is ahead at 2 of the 3 "
              "coverage levels (largest gap %+.1f in the NARROW model's favour) and the wide model's single win is %+.1f "
              "points. Width has now failed twice today (here, and -0.017 on language loss)."
              % (100 * min(gaps.values()), 100 * max(gaps.values())))
    else:
        print("  CAPACITY BUYS SAMPLE EFFICIENCY: P2 and P3 support it, largest gain %+.1f points at low coverage."
              % (100 * gaps[100]))
    os.makedirs("lens/runs", exist_ok=True)
    with open("lens/runs/COVERAGE-VS-SIZE.json", "w") as f:
        json.dump({"rows": rows, "steps": etc.STEPS, "predictions": {"P1": p1, "P2": p2, "P3": p3}}, f, indent=1)
    print("\nsaved lens/runs/COVERAGE-VS-SIZE.json")


if __name__ == "__main__":
    main()
