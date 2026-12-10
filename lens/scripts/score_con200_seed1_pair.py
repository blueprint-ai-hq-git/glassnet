#!/usr/bin/env python3
"""Score the CON200 coverage contrast on BOTH seeds at the epochs that were
pre-registered, and refuse to print a verdict if an arm is missing.

WHY THIS EXISTS
  The seed-0 contrast (S1 coverage 26.96 vs S1b no-coverage 22.73 at ep16,
  delta -4.23) was one seed. lens/scripts/run_con200_seed1_pair.sh replicates
  both arms at seed 1. The gate in lens/runs/CON200-S1B-PREDICTION.txt is:
  the sentence "coverage from step 0 helps" STANDS only if, at the registered
  ep16, the delta has the same sign on seed 1 AND |delta| >= 2.00; otherwise
  it is withdrawn, not softened. Magnitude is reported as a two-seed range.

METRIC
  val_asst_acc (BY POSITION) is the registered metric - that is what the ep9
  and ep16 notes in the prediction file used. val_acc is printed beside it for
  context but never decides anything.

USAGE
  .venv-gpu/bin/python3 lens/scripts/score_con200_seed1_pair.py [--epoch 16]
Exit 0 = full verdict printed. Exit 1 = an arm has not reached the epoch yet.
"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CHAT = os.path.join(ROOT, "lens", "runs", "chat")

# seed -> arm -> history file. seed 0 arms were produced by earlier scripts.
ARMS = {
    0: {
        "S1":  "denscon200_s1_history.jsonl",       # coverage (density-partition)
        "S1b": "denscon200_s1b_history.jsonl",      # frozen mask, no coverage
    },
    1: {
        "S1":  "denscon200_s1_seed1_history.jsonl",
        "S1b": "denscon200_s1b_seed1_history.jsonl",
    },
}
FLOOR = 2.00  # pre-registered |delta| floor in points


def read_epoch(name, epoch):
    path = os.path.join(CHAT, name)
    if not os.path.exists(path):
        return None
    out = None
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            if d.get("epoch") == epoch:
                out = d
    return out


def pct(rec, key):
    v = rec.get(key) if rec else None
    return None if v is None else v * 100.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epoch", type=int, default=16)
    args = ap.parse_args()
    ep = args.epoch

    rows = {}
    missing = []
    for seed, arms in ARMS.items():
        for arm, fname in arms.items():
            rec = read_epoch(fname, ep)
            asst = pct(rec, "val_asst_acc")
            rows[(seed, arm)] = {"asst": asst, "acc": pct(rec, "val_acc")}
            if asst is None:
                missing.append(f"seed{seed} {arm} ({fname})")

    print(f"CON200 coverage contrast at ep{ep}   metric = val_asst_acc (BY POSITION)")
    print(f"{'seed':>4} {'S1 cov':>9} {'S1b nocov':>10} {'delta':>8}   {'val_acc S1/S1b':>16}")
    for seed in sorted(ARMS):
        a, b = rows[(seed, "S1")]["asst"], rows[(seed, "S1b")]["asst"]
        if a is None or b is None:
            print(f"{seed:>4} {'--':>9} {'--':>10} {'--':>8}   pending")
            continue
        print(f"{seed:>4} {a:>8.2f}% {b:>9.2f}% {a - b:>+8.2f}   "
              f"{rows[(seed,'S1')]['acc']:.2f}/{rows[(seed,'S1b')]['acc']:.2f}")

    if missing:
        print("\nNOT SCORED - these arms have not reached ep%d: %s" % (ep, "; ".join(missing)))
        print("No verdict. The pair is incomplete, so no sentence moves.")
        return 1

    deltas = {s: rows[(s, "S1")]["asst"] - rows[(s, "S1b")]["asst"] for s in ARMS}
    signs = {d > 0 for d in deltas.values()}
    floor_ok = all(abs(d) >= FLOOR for d in deltas.values())
    print()
    print(f"seed-0 delta {deltas[0]:+.2f}   seed-1 delta {deltas[1]:+.2f}   "
          f"mean {sum(deltas.values())/len(deltas):+.2f}")
    print(f"GATE sign repeats: {'YES' if len(signs) == 1 else 'NO'}   "
          f"|delta| >= {FLOOR:.2f} on every seed: {'YES' if floor_ok else 'NO'}")
    if len(signs) == 1 and floor_ok:
        lo = min(abs(d) for d in deltas.values())
        hi = max(abs(d) for d in deltas.values())
        print(f"VERDICT: PASS - coverage from step 0 helps, two-seed range "
              f"{lo:.2f}..{hi:.2f} points")
    else:
        print("VERDICT: FAIL - the sentence is withdrawn, not softened")
    return 0


if __name__ == "__main__":
    sys.exit(main())
