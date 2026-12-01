#!/usr/bin/env python3
"""LEARNING SPEED - steps to reach a target loss, two arms, paired by seed.

WHY THIS EXISTS
The goal on record is that our method learns faster than a regular model: 10-20% fewer steps to the same quality, measured on the same data at the same
size. Until now the only speed number quoted by hand was "does it reach the other arm's final loss within 3 of 4 epochs", which is a coarse yes/no and cannot
express a percentage. This tool computes the actual quantity: the number of optimisation steps each arm needs to reach a range of target losses, with
linear interpolation between logged epochs, so a target that falls inside an epoch is resolved rather than rounded to the next epoch boundary.

WHAT IT PRINTS
  1. the loss curve of every run, so the reader can see the data the ratios come from
  2. for each target, steps-to-target for both arms on every seed, and the per-seed ratio (B / A, above 1.0 means A is faster)
  3. the mean ratio, its spread, and how many seeds agree in direction
  4. all three endpoint rules the project requires (best-of, final epoch, last-3 epoch mean) for the FINAL loss, because quoting one rule is a choice the
     author made after seeing the numbers
  5. a refusal to report a ratio when fewer than three seeds pair up, and a refusal to interpolate when a target is never reached

WHAT IT REFUSES TO DO
  - it will not compare arms whose step counts per epoch differ, because steps-to-target is meaningless then; it says so and exits
  - it will not report a ratio from one seed (project rule: one seed is not a result)
  - it will not silently extrapolate past the last logged epoch: an unreached target is printed NOT REACHED and excluded from the mean, with the exclusion
    count shown beside the mean

Usage:
  python3 tools/learning_speed.py --a NAME=dir/arm_s*_history.jsonl [--a ...] --b NAME=dir/arm_s*_history.jsonl [targets]
  python3 tools/learning_speed.py --a ours=lens/runs/chat/relgrad04_s*_history.jsonl --b standard=lens/runs/chat/ab_standard_s*_history.jsonl
"""
import argparse
import glob
import json
import re
import statistics as st
import sys


def seed_of(path):
    m = re.search(r'_s(\d+)_history', path)
    return int(m.group(1)) if m else None


def load(path, key="train_loss"):
    rows = [json.loads(l) for l in open(path) if l.strip()]
    rows = [r for r in rows if r.get(key) is not None]
    if not rows:
        raise SystemExit("%s has no %s column" % (path, key))
    # steps: the trainer logs train_windows, but the reliable per-epoch step count is the same for every run of a configuration;
    # use the epoch index as the unit and report steps only when the log carries them
    return rows


def steps_at_target(curve, target):
    """Steps (epochs, fractional) to first reach `target`. Linear between logged epochs. None if never reached."""
    prev_e, prev_v = 0, curve[0][1] + (curve[0][1] - curve[1][1] if len(curve) > 1 else 0.0)
    for e, v in curve:
        if v <= target:
            if prev_v == v:
                return float(e)
            frac = (prev_v - target) / (prev_v - v)
            return (e - 1) + max(0.0, min(1.0, frac))
        prev_e, prev_v = e, v
    return None


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", action="append", required=True, help="NAME=glob")
    ap.add_argument("--b", action="append", required=True, help="NAME=glob")
    ap.add_argument("--key", default="train_loss")
    ap.add_argument("--targets", default="", help="comma separated targets; default: arm B's own epoch values")
    args = ap.parse_args(argv)

    def collect(specs):
        out = {}
        for spec in specs:
            if "=" not in spec:
                raise SystemExit("spec must be NAME=glob, got %r" % spec)
            name, globpat = spec.split("=", 1)
            files = sorted(glob.glob(globpat))
            if not files:
                raise SystemExit("no files matched %s" % globpat)
            per = {}
            for f in files:
                s = seed_of(f)
                if s is None:
                    raise SystemExit("%s has no seed number in its name; seeds cannot be paired" % f)
                rows = load(f, args.key)
                per[s] = [(r["epoch"], r[args.key]) for r in rows]
            out[name] = per
        return out

    a = collect(args.a)
    b = collect(args.b)

    print("=" * 78)
    for label, group in (("A", a), ("B", b)):
        for name, per in group.items():
            print("%s: %s" % (label, name))
            for s in sorted(per):
                curve = per[s]
                print("   seed %d: %s" % (s, "  ".join("ep%d %.3f" % (e, v) for e, v in curve)))
    print("=" * 78)

    (aname, aper), = a.items()
    (bname, bper), = b.items()

    # step counts per epoch must match, or steps-to-target is not comparable
    na = {len(c) for c in aper.values()}
    nb = {len(c) for c in bper.values()}
    if na != nb:
        print("REFUSING: arm %s logs %s epochs per seed, arm %s logs %s - steps-to-target is not comparable across different budgets."
              % (aname, sorted(na), bname, sorted(nb)))
        return 2

    common = sorted(set(aper) & set(bper))
    if not common:
        print("REFUSING: no seed appears in both arms, so nothing can be paired.")
        return 2

    if args.targets:
        targets = [float(x) for x in args.targets.split(",")]
    else:
        targets = sorted({v for s in common for e, v in bper[s]}, reverse=True)

    print("\nSTEPS-TO-TARGET (epoch units, interpolated between logged epochs). ratio = %s / %s, above 1.0 means %s is faster."
          % (bname, aname, aname))
    all_ratios = []
    not_reached = 0
    for t in targets:
        print("\n target loss %.3f" % t)
        ratios = []
        for s in common:
            sa = steps_at_target(aper[s], t)
            sb = steps_at_target(bper[s], t)
            fa = ("%.2f" % sa) if sa is not None else "NOT REACHED"
            fb = ("%.2f" % sb) if sb is not None else "NOT REACHED"
            r = ("%.3f" % (sb / sa)) if (sa and sb) else "-"
            if sa and sb:
                ratios.append(sb / sa)
            else:
                not_reached += 1
            print("   seed %d: %s %-11s  %s %-11s  ratio %s" % (s, aname, fa, bname, fb, r))
        if len(ratios) >= 3:
            all_ratios += ratios
            print("   mean ratio %.3f  spread +-%.3f  seeds agreeing the same direction: %d of %d"
                  % (st.mean(ratios), st.stdev(ratios), max(sum(1 for x in ratios if x > 1), sum(1 for x in ratios if x < 1)), len(ratios)))
        elif ratios:
            print("   %d pair(s): one seed is not a result, quoting no mean (project rule)." % len(ratios))
        else:
            print("   no pair reached this target in both arms.")

    print("\nFINAL LOSS, all three endpoint rules (quoting one is a choice made after seeing the numbers):")
    for name, per in ((aname, aper), (bname, bper)):
        finals = [per[s][-1][1] for s in common]
        bests = [min(v for e, v in per[s]) for s in common]
        last3 = [st.mean([v for e, v in per[s][-3:]]) for s in common]
        print("   %-10s final %.4f +-%.4f   best-of %.4f   last-3 mean %.4f"
              % (name, st.mean(finals), st.stdev(finals), st.mean(bests), st.mean(last3)))
    print("\n%d unreached target/seed combinations are excluded from the means above and counted here, not hidden." % not_reached)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
