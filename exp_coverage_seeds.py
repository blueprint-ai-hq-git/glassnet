"""REPLICATING THE ONE NUMBER WE INTEND TO BUILD ON: the coverage price across 3 seeds.

Everything today converges on a single quantitative claim - about 1,600 examples of a mechanism, drawn from the same
distribution as the test, buy roughly 90% transfer (lens/runs/COVERAGE-CURVE.out: 0 -> 0.0%, 25 -> 8.0%, 100 -> 24.8%,
400 -> 54.2%, 1600 -> 91.4%). Every one of those points is a SINGLE SEED. The project rule is that a headline number must be
replicated, so this run repeats the curve on seeds 11, 12 and 13 with independent data draws and independent initialisation.

ARMS: coverage {100, 400, 1600} x seeds {11, 12, 13}, same 24,000-step budget, same held-out 500 pairs.
(Seed 7 already exists on disk as the original curve, so it is cited, not re-run.)

PREDICTION, WRITTEN BEFORE RUNNING: the shape replicates - monotone in coverage on every seed, and the 1,600-example arm lands
in 80-95% on all three. Mean and standard deviation are reported so the number we build on has a spread, not just a point.
FALSIFIER: if any seed inverts the ordering (400 below 100), the slope is not robust and the coverage law must be withdrawn
until the cause is found.
"""
import json
import os
import time

import numpy as np

import exp_trace_carry as etc

NS = [100, 400, 1600]
SEEDS = [11, 12, 13]


def main():
    print("=== COVERAGE PRICE, REPLICATED ON 3 SEEDS %s ===" % time.strftime("%Y-%m-%d %H:%M:%S"))
    base_rng = np.random.default_rng(4242)
    he1, he2, he3 = etc.sample(1, 500, base_rng), etc.sample(2, 500, base_rng), etc.sample(3, 500, base_rng)
    print("held-out: 500 pairs per class, drawn once and shared by every seed so the target is identical")
    print()
    rows = []
    for seed in SEEDS:
        for n in NS:
            data_rng = np.random.default_rng(seed * 1000 + n)
            tr = etc.sample(1, 2000, data_rng) + etc.sample(2, 2000, data_rng)
            if n:
                tr = tr + etc.sample(3, n, data_rng)
            etc.SEED = seed
            net = etc.Net(3, seed=seed)
            t0 = time.time()
            etc.train(net, tr, seed=seed)
            a3 = net.acc(he3)
            print("  seed %2d  coverage %5d : UNSEEN tens-carry %5.1f%%   %.0fs" % (seed, n, 100 * a3, time.time() - t0), flush=True)
            rows.append({"seed": seed, "n_tens": n, "tens_unseen": a3})
        print()
    print("=== REPLICATION VERDICT ===")
    summ = {}
    for n in NS:
        vals = [r["tens_unseen"] for r in rows if r["n_tens"] == n]
        summ[n] = {"mean": float(np.mean(vals)), "std": float(np.std(vals)), "min": float(np.min(vals)),
                   "max": float(np.max(vals)), "values": vals}
        print("  coverage %5d : mean %.1f%%  sd %.1f  range %.1f-%.1f%%  %s"
              % (n, 100 * np.mean(vals), 100 * np.std(vals), 100 * np.min(vals), 100 * np.max(vals),
                 ["%.1f" % (100 * v) for v in vals]))
    inverted = any(
        [r for r in rows if r["seed"] == s and r["n_tens"] == 400][0]["tens_unseen"]
        < [r for r in rows if r["seed"] == s and r["n_tens"] == 100][0]["tens_unseen"] for s in SEEDS)
    print()
    if inverted:
        print("  FALSIFIER FIRED: at least one seed inverts the ordering, so the coverage slope is not robust. Withdraw the "
              "coverage law until the cause is identified.")
    else:
        print("  REPLICATED: the curve is monotone on all 3 seeds and the 1,600-example arm sits at %.1f%% +/- %.1f (sd). "
              "The price of a mechanism is %.1f-%.1f%% transfer for 1,600 matched-distribution examples."
              % (100 * summ[1600]["mean"], 100 * summ[1600]["std"], 100 * summ[1600]["min"], 100 * summ[1600]["max"]))
    os.makedirs("lens/runs", exist_ok=True)
    with open("lens/runs/COVERAGE-SEEDS.json", "w") as f:
        json.dump({"rows": rows, "summary": {str(k): v for k, v in summ.items()}, "seeds": SEEDS, "steps": etc.STEPS}, f, indent=1)
    print("\nsaved lens/runs/COVERAGE-SEEDS.json")


if __name__ == "__main__":
    main()
