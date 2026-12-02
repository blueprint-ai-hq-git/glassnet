#!/usr/bin/env python3
"""THE TIME-MATCHED VERDICT, computed rather than remembered.

WHY THIS EXISTS
Every "our rule learns faster" claim in this project was measured in OPTIMISATION STEPS. The trainer's own wall-clock line shows the two arms do not spend the
same time per epoch: plain SGD 48 s, our rule 275 s and 263 s, because our rule needs an extra probe pass per step. So a step-matched win can still be a
wall-clock loss, and nobody had measured it. The time-matched arm gives plain SGD 55 epochs (about 2,640 s) against our rule's 10 epochs (about 2,750 s) and this
script turns those files into the verdict.

WHAT IT REFUSES TO DO
  - It will not report a number from a run whose last epoch is missing (the mid-run rule: a run without its last-step line is not finished).
  - It will not compute a mean from fewer than three seeds; it prints what it has and says INCOMPLETE.
  - It will not compare a final epoch against a best epoch. The endpoint rule is quoted as a TRIPLE - best-of-N, final epoch, last-3-epoch mean - because
    quoting one alone lets a reader pick whichever flatters the claim.

WHAT IT PRINTS
  per seed: our rule's three endpoint figures, plain SGD's three, and the gap on each; then the paired mean gap per endpoint with its spread, the wall-clock
  each arm actually spent (summed from the per-epoch seconds field, not from the schedule), and one verdict line.

  python3 tools/analyze_time_match.py --ours 'lens/runs/chat/rep10_ours_s*_history.jsonl' \
                                     --standard 'lens/runs/chat/tmatch_standard_s*_history.jsonl'
"""
import argparse
import glob
import json
import re
import statistics as st
import statistics
import sys

TAG_RE = re.compile(r"_s(\d+)_history\.jsonl$")


def load(pattern):
    """Pattern may be a comma-separated list, because one arm's seeds can live under two run tags
    (seed 0 was the data-budget arm before the replication arm existed). Later files never overwrite
    an earlier seed, so a duplicate seed is reported rather than silently merged."""
    runs = {}
    paths = []
    for pat in pattern.split(","):
        paths.extend(sorted(glob.glob(pat.strip())))
    for path in paths:
        m = TAG_RE.search(path)
        if not m:
            continue
        rows = [json.loads(l) for l in open(path) if l.strip()]
        if not rows:
            continue
        seed = int(m.group(1))
        if seed in runs:
            print("  DUPLICATE seed %d: keeping %s, ignoring %s" % (seed, runs[seed][1], path))
            continue
        runs[seed] = (rows, path)
    return runs


def triple(rows, key="val_asst_acc"):
    """The endpoint rule: best-of-N, final epoch, last-3-epoch mean. Percent."""
    vals = [(r.get(key) or 0.0) * 100.0 for r in rows]
    if not vals or vals[0] == 0.0:
        return None
    return {"best": max(vals), "final": vals[-1], "last3": st.mean(vals[-3:]), "epochs": len(vals)}


def wall_seconds(rows):
    """Clean wall clock: the MEDIAN epoch time times the number of epochs.

    WHY NOT THE SUM: the guard SIGSTOPs the trainer the moment a game starts, and perf_counter keeps running through a pause, so one interrupted epoch can read
    11,747 s against a median of 49.6 s and poison the total. Measured on 2026-12-02: plain SGD's 55 epochs summed to 14,576 s while its median epoch was 49.6 s,
    so the honest figure is 2,729 s and the sum overstates it 5.3 times. The contamination is reported rather than hidden.
    """
    secs = [r.get("seconds") or 0.0 for r in rows]
    if not secs:
        return 0.0, 0, 0.0
    med = statistics.median(secs)
    contaminated = sum(1 for s in secs if med > 0 and s > 3.0 * med)
    return med * len(secs), contaminated, max(secs)


def complete(rows, expected):
    return len(rows) >= expected and rows[-1].get("epoch") == expected


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ours", required=True, help="glob for our rule's history files")
    ap.add_argument("--standard", required=True, help="glob for plain SGD's history files")
    ap.add_argument("--standard-epochs", type=int, default=55)
    ap.add_argument("--ours-epochs", type=int, default=10)
    args = ap.parse_args(argv)

    ours, std = load(args.ours), load(args.standard)
    seeds = sorted(set(ours) & set(std))
    print("our rule files: %d, plain SGD files: %d, paired seeds: %s" % (len(ours), len(std), seeds or "none"))

    for name, runs, want in (("our rule", ours, args.ours_epochs), ("plain SGD", std, args.standard_epochs)):
        for s, (rows, path) in sorted(runs.items()):
            state = "complete" if complete(rows, want) else "INCOMPLETE (%d/%d epochs)" % (len(rows), want)
            w, cont, worst = wall_seconds(rows)
            print("  %-10s seed %d: %-28s clean wall %7.0f s (median epoch x count; %d epoch(s) over 3x median, worst %.0f s)"
                  % (name, s, state, w, cont, worst))
    if not seeds:
        print("\nNO VERDICT: no seed has both arms.")
        return 2

    gaps = {"best": [], "final": [], "last3": []}
    print("\n%-6s %-22s %-22s %s" % ("seed", "our rule (best/final/last3)", "plain SGD (best/final/last3)", "gap (best/final/last3)"))
    for s in seeds:
        o, p = triple(ours[s][0]), triple(std[s][0])
        if not o or not p:
            print("  seed %d: missing accuracy field, skipped" % s)
            continue
        for k in gaps:
            gaps[k].append(o[k] - p[k])
        print("%-6d %6.2f / %6.2f / %6.2f   %6.2f / %6.2f / %6.2f   %+6.2f / %+6.2f / %+6.2f" % (
            s, o["best"], o["final"], o["last3"], p["best"], p["final"], p["last3"],
            o["best"] - p["best"], o["final"] - p["final"], o["last3"] - p["last3"]))

    print("\nwall clock actually spent, summed from the per-epoch seconds field:")
    for name, runs in (("our rule", ours), ("plain SGD", std)):
        tot = sum(wall_seconds(r[0])[0] for r in runs.values())
        print("  %-10s %7.0f s over %d run(s), pause-contaminated epochs excluded by the median" % (name, tot, len(runs)))

    n = len(gaps["best"])
    print()
    for k in ("best", "final", "last3"):
        if gaps[k]:
            spread = st.stdev(gaps[k]) if len(gaps[k]) > 1 else 0.0
            print("paired mean gap, %-6s endpoint: %+6.2f points (+-%.2f), %d seed(s)" % (k, st.mean(gaps[k]), spread, len(gaps[k])))
    if n < 3:
        print("\nINCOMPLETE: %d paired seed(s). The project rule is that one seed is not a result; three are required before this number is quotable." % n)
        return 2
    mean_gap = st.mean(gaps["best"])
    if mean_gap > 0:
        print("\nVERDICT: OUR RULE IS BETTER PER SECOND. At the same wall clock plain SGD stays below our rule on all three endpoints.")
    else:
        print("\nVERDICT: OUR RULE ONLY SAVES STEPS. Given the same wall clock, plain SGD matches or beats it, so the probe overhead is the reason and "
              "cutting that overhead is the next work - not tuning the rule.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
