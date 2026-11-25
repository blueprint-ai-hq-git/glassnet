"""DOES GUARANTEED REPRESENTATION BEAT RANDOM SAMPLING AT EQUAL EXAMPLE COUNT?

The coverage law is replicated: ~1,600 examples of a mechanism drawn from the natural distribution buy 90.9% +/- 1.4
(lens/runs/COVERAGE-SEEDS.out). And a skewed, hand-curated set was 46.8 points WORSE (COVERAGE-BOUNDARY.out). So the rule is
"match the test distribution" - but that leaves one open question: is random sampling already good enough, or does GUARANTEEING
the representation help?

At low counts random sampling can miss a subtype entirely by luck. Stratified sampling (lens/coverage.py) guarantees each subtype
appears in its natural proportion. If that matters, it matters MOST when examples are few - which is exactly where a data budget
hurts.

THE TWO TENS-CARRY SUBTYPES, both must be represented:
  causal  a1+b1 = 9 and the units carry supplies the last unit       (45+55=100, 87+19=106)
  direct  a1+b1 >= 10 on their own                                   (60+50=110, 47+85=132)

ARMS (same net, same base set 2000 no-carry + 2000 units-carry, same 24,000 steps):
  random      N tens-carry pairs drawn uniformly from the natural distribution
  stratified  N pairs split across the two subtypes in their NATURAL proportions (guaranteed, not hoped)
N = 25, 100, 400. Tested on 500 held-out natural tens-carry pairs.

PREDICTION, WRITTEN BEFORE RUNNING: at N=25 and N=100 stratified beats random by at least 5 points, because at those counts an
unlucky draw can leave the rarer subtype absent. At N=400 the advantage shrinks below 3 points, because random sampling
converges to the same proportions on its own.
FALSIFIER: if stratified is within 3 points of random at EVERY count, guaranteed representation buys nothing and plain random
volume is all that matters.
"""
import json
import os
import time
from collections import Counter

import numpy as np

import exp_trace_carry as etc

NS = [25, 100, 400]
HOLDOUT = 500


def subtype(a, b):
    u = (a % 10 + b % 10) >= 10
    if (a // 10 + b // 10) == 9 and u:
        return "causal"
    return "direct"


def natural_subtype_weights():
    c = Counter()
    for a in range(100):
        for b in range(100):
            if etc.klass(a, b) == 3:
                c[subtype(a, b)] += 1
    tot = float(sum(c.values()))
    return {k: v / tot for k, v in c.items()}


def draw(kind, n, rng, weights):
    out, guard = [], 0
    if kind == "stratified":
        target = {k: max(1, int(round(n * w))) if n >= 10 else (1 if w > 0.25 else 0) for k, w in weights.items()}
        while sum(target.values()) != n:                     # land exactly on n
            k = max(weights, key=weights.get) if sum(target.values()) < n else max(target, key=target.get)
            target[k] += 1 if sum(target.values()) < n else -1
        for want_case, want in target.items():
            got = 0
            while got < want and guard < n * 3000:
                guard += 1
                a, b = int(rng.integers(0, 100)), int(rng.integers(0, 100))
                if etc.klass(a, b) != 3 or subtype(a, b) != want_case:
                    continue
                r = a + b
                out.append((a, b, [(r // 100) % 10, (r // 10) % 10, r % 10], (r // 100) % 10))
                got += 1
    else:
        while len(out) < n and guard < n * 3000:
            guard += 1
            a, b = int(rng.integers(0, 100)), int(rng.integers(0, 100))
            if etc.klass(a, b) != 3:
                continue
            r = a + b
            out.append((a, b, [(r // 100) % 10, (r // 10) % 10, r % 10], (r // 100) % 10))
    if len(out) < n:
        raise RuntimeError("drew only %d of %d for %s n=%d" % (len(out), n, kind, n))
    return out


def run(kind, n, he3, weights, seed=7):
    rng = np.random.default_rng(9000 + n)
    tr = etc.sample(1, 2000, rng) + etc.sample(2, 2000, rng) + draw(kind, n, rng, weights)
    got = Counter(subtype(a, b) for a, b, _, _ in tr if etc.klass(a, b) == 3)
    etc.SEED = seed
    net = etc.Net(3, seed=seed)
    t0 = time.time()
    etc.train(net, tr, seed=seed)
    acc = net.acc(he3)
    print("  %-10s n=%3d : subtypes drawn %s | UNSEEN tens-carry %5.1f%% | %.0fs"
          % (kind, n, dict(got), 100 * acc, time.time() - t0), flush=True)
    return {"arm": kind, "n": n, "subtypes": dict(got), "tens_unseen": acc}


def main():
    global NS
    it = os.environ.get("STRAT_STEPS")
    if it:
        etc.STEPS = int(it)          # smoke-test hook: prove the control flow in seconds before burning 10 minutes
    if os.environ.get("STRAT_NS"):
        NS = [int(x) for x in os.environ["STRAT_NS"].split(",")]
    print("=== STRATIFIED vs RANDOM at equal count %s (steps %d, ns %s) ===" % (time.strftime("%Y-%m-%d %H:%M:%S"), etc.STEPS, NS))
    w = natural_subtype_weights()
    print("natural subtype proportions among tens-carry pairs: %s"
          % {k: "%.1f%%" % (100 * v) for k, v in w.items()})
    rng = np.random.default_rng(1234)
    he3 = etc.sample(3, HOLDOUT, rng)
    print()
    rows = []
    for n in NS:
        rows.append(run("random", n, he3, w))
        rows.append(run("stratified", n, he3, w))
        print()
    r = {(x["arm"], x["n"]): x["tens_unseen"] for x in rows}
    print("=== VERDICT ===")
    gains = {}
    for n in NS:
        g = r[("stratified", n)] - r[("random", n)]
        gains[n] = g
        print("  n=%3d : random %5.1f%%  stratified %5.1f%%  gain %+.1f pts" % (n, 100 * r[("random", n)], 100 * r[("stratified", n)], 100 * g))
    # derive every verdict line from the counts this run actually produced, never from hardcoded keys
    low = [n for n in NS if n <= 100]
    low_ok = bool(low) and all(gains[n] >= 0.05 for n in low)
    high = [n for n in NS if n >= 400]
    print()
    if low:
        print("  P1 stratified +5 at low counts %s : %s" % (low, "MET" if low_ok else "NOT MET"))
    if high:
        print("  P2 advantage under 3 pts at %s : %s  (%+.1f pts)"
              % (high, "MET" if all(abs(gains[n]) < 0.03 for n in high) else "NOT MET", 100 * gains[high[-1]]))
    # SEVENTH VERDICT BUG, fixed here: this printed "FALSIFIER FIRED: guaranteed representation buys nothing" on arms whose
    # realised subtype counts were IDENTICAL or within 3 examples. When the two arms draw the same mixture, no outcome can
    # test representation - the honest label is INADEQUATE_TEST, never a falsified hypothesis.
    identical = []
    for n in NS:
        rc = [x["subtypes"] for x in rows if x["arm"] == "random" and x["n"] == n][0]
        sc = [x["subtypes"] for x in rows if x["arm"] == "stratified" and x["n"] == n][0]
        diff = sum(abs(rc.get(k, 0) - sc.get(k, 0)) for k in set(rc) | set(sc))
        if diff <= 3:
            identical.append((n, diff))
    if identical:
        print("\n  INADEQUATE_TEST: at %s the two arms drew effectively the same mixture (total subtype count difference %s), "
              "so this run cannot test whether representation matters. NOT a falsification - an underpowered comparison. To "
              "test it properly, random sampling must be given a real chance to miss a subtype: very low counts, or a much "
              "rarer case." % ([x[0] for x in identical], [x[1] for x in identical]))
    elif gains and all(abs(g) < 0.03 for g in gains.values()):
        print("\n  FALSIFIER FIRED: guaranteed representation buys nothing at any count. Plain random volume from the natural "
              "distribution is all that matters.")
    elif low_ok and low:
        print("\n  REPRESENTATION MATTERS WHEN EXAMPLES ARE SCARCE: stratification is worth %+.1f points at n=25 and %+.1f at "
              "n=100, and the advantage fades to %+.1f by n=400. Same conclusion as the coverage law, sharpened: it is not "
              "volume alone, it is volume WITH representation, and the representation premium is largest where the budget is tight."
              % (100 * gains[low[0]], 100 * gains[low[-1]], 100 * gains[sorted(gains)[-1]]))
    else:
        print("\n  MIXED: stratification did not deliver the predicted +5 at every low count (%s). Recorded as a partial "
              "failure of the prediction, not a win." % {n: "%+.1f" % (100 * gains[n]) for n in NS})
    os.makedirs("lens/runs", exist_ok=True)
    with open("lens/runs/STRATIFIED-VS-RANDOM.json", "w") as f:
        json.dump({"rows": rows, "gains": {str(k): v for k, v in gains.items()}, "natural_weights": w, "holdout": HOLDOUT}, f, indent=1)
    print("\nsaved lens/runs/STRATIFIED-VS-RANDOM.json")


if __name__ == "__main__":
    main()
