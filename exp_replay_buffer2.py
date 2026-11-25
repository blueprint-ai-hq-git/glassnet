"""REPLAY BUFFER PART 2: where exactly does the 80% bar get crossed?

Part 1 (lens/runs/REPLAY-BUFFER.out) measured, two seeds each:
    none 0.8% retention | buf128 23.5% | buf512 75.9% | buf4096 100.0%
monotone, but 512 MISSED the pre-registered 80% bar (worst seed 74.7%). So the question is unfinished: find the smallest
buffer that actually clears it. This run adds the two sizes in between and nothing else, and its numbers are recorded
alongside part 1 rather than replacing it.

This script also exists because part 1 crashed at the save step with NameError: name 'os' is not defined - the numbers had
already printed correctly, so they stand, but no JSON was written. Fixed here and in the original.

PREDICTION, WRITTEN BEFORE RUNNING: the 80% bar is crossed between 512 and 1,024 examples, because retention rose 75.9 - 23.5
= 52.4 points from 128 to 512, and that curve is steepest in its middle. buf1024 should land 85-95%, buf2048 95-100%.
FALSIFIER: if buf1024 is still under 80%, retention needs a buffer within an order of magnitude of the whole task, and
"constant memory" is not established at this scale.
"""
import json
import os
import time

import numpy as np

from exp_replay_buffer import BATCH, LR, STEPS_A, STEPS_B, run_one
from exp_forgetting import split_pairs

ARMS = [("buf1024", 1024), ("buf2048", 2048)]
SEEDS = [7, 8]


def main():
    print("=== REPLAY BUFFER PART 2: where does the 80%% bar get crossed? %s ===" % time.strftime("%Y-%m-%d %H:%M:%S"))
    rng = np.random.default_rng(1234)
    A_tr, A_he = split_pairs("+", 4000, 400, rng)
    B_tr, B_he = split_pairs("-", 4000, 400, rng)
    rows = []
    for seed in SEEDS:
        for name, buf in ARMS:
            rows.append(run_one(name, buf, seed, A_tr, A_he, B_tr, B_he))
        print(flush=True)
    print("=== VERDICT ===")
    summ = {}
    for name, _ in ARMS:
        rr = [r for r in rows if r["arm"] == name]
        ret = [r["accA_after"] / max(r["accA_before"], 1e-9) for r in rr]
        summ[name] = {"retention_mean": float(np.mean(ret)), "retention_min": float(np.min(ret)),
                      "accB_mean": float(np.mean([r["accB"] for r in rr]))}
        print("  %-8s retention mean %5.1f%% (worst seed %5.1f%%)  B %5.1f%%"
              % (name, 100 * np.mean(ret), 100 * np.min(ret), 100 * summ[name]["accB_mean"]))
    print()
    for name, _ in ARMS:
        ok = summ[name]["retention_min"] >= 0.80
        print("  %s clears the 80%% bar on its WORST seed : %s (%.1f%%)"
              % (name, "YES" if ok else "NO", 100 * summ[name]["retention_min"]))
    if summ["buf1024"]["retention_min"] < 0.80:
        print("\n  FALSIFIER FIRED: 1,024 examples still miss 80%%. The buffer must be within an order of magnitude of the "
              "whole task, so constant memory is NOT established at this scale.")
    else:
        print("\n  SMALLEST SUFFICIENT BUFFER so far: %s. Replay needs a fraction of the past, not all of it."
              % ("buf1024" if summ["buf1024"]["retention_min"] >= 0.80 else "buf2048"))
    os.makedirs("lens/runs", exist_ok=True)
    with open("lens/runs/REPLAY-BUFFER2.json", "w") as f:
        json.dump({"rows": rows, "summary": summ, "seeds": SEEDS, "steps": [STEPS_A, STEPS_B],
                   "lr": LR, "batch": BATCH, "note": "part 2; part 1 numbers are in REPLAY-BUFFER.out"}, f, indent=1)
    print("saved lens/runs/REPLAY-BUFFER2.json")


if __name__ == "__main__":
    main()
