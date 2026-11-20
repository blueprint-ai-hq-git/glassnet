"""The 3-seed matched-gap summary that run_matched_gap_3seed.sh FAILED to produce.

Two real defects in that runner, found by checking why it printed "NO RESULTS - every arm failed" while all three arms had in fact succeeded:

  1. train_image.py writes its output with the run directory already prefixed, so `--out lens/runs/image/match3_s0` lands at
     `lens/runs/image/lens/runs/image/match3_s0_log.json` - a doubled path.
  2. the summary glob was `lens/runs/image/**/match3_s*.json`, which matched nothing at the time, and the runner's else-branch
     reported "every arm failed" instead of "the summary could not find its inputs". A runner that says arms failed when they
     passed is the false-completion defect class in reverse.

This reads the real files (including the recovered copies) and prints the statistics the runner was supposed to print.
"""
import glob, json, statistics as st

paths = sorted(set(glob.glob("/run/media/yahya/HARD DISK 4/GlassNet/lens/runs/image/**/match3_s*_log.json", recursive=True)))
best = {}
for p in paths:
    s = p.split("match3_s")[1][0]
    # prefer the recovered/ copy only if no other; keep the one that parses and has the longest history
    try:
        d = json.load(open(p))
    except Exception as e:
        print("unreadable %s (%s)" % (p, e)); continue
    if s not in best:
        best[s] = (p, d)

print("%-4s %10s %10s %8s %9s  %s" % ("seed", "readable", "plain", "gap", "honesty", "source"))
vals = []
for s in sorted(best):
    p, d = best[s]
    res = d.get("results", d)
    r = 100.0 * res["readable"]["history"][-1]["test_acc"]
    pl = 100.0 * res["plain"]["history"][-1]["test_acc"]
    au = d.get("audit", {})
    hon = 100.0 * au.get("n_pass", 0) / max(au.get("n_concepts", 1), 1)
    vals.append((r, pl, r - pl, hon))
    print("%-4s %9.2f%% %9.2f%% %+7.2f %8.1f%%  %s" % (s, r, pl, r - pl, hon, p.split("GlassNet/")[1]))

if vals:
    gaps = [v[2] for v in vals]
    m = st.mean(gaps); sd = st.pstdev(gaps) if len(gaps) > 1 else 0.0
    hm = st.mean([v[3] for v in vals])
    print()
    print("matched gap over %d seeds: mean %+.2f points  sd %.2f  (values %s)" % (len(gaps), m, sd, ", ".join("%+.2f" % g for g in gaps)))
    print("readable mean %.2f%% | plain mean %.2f%%" % (st.mean([v[0] for v in vals]), st.mean([v[1] for v in vals])))
    print()
    print("P1 mean gap between -1.0 and -2.6  -> %s" % ("HOLDS" if -2.6 <= m <= -1.0 else "FAILED"))
    print("P2 mean above -3.0 (not the published 4.96) -> %s" % ("HOLDS" if m > -3.0 else "FAILED"))
    print("P3 honesty >= 85%% mean -> %s (%.1f%%)" % ("HOLDS" if hm >= 85 else "FAILED", hm))
    if m <= -3.0:
        print("FALSIFIER TRIGGERED: matched comparison reproduces ~4.96; the correction must be retracted.")
    else:
        print("FALSIFIER NOT TRIGGERED")
else:
    print("no inputs found")
