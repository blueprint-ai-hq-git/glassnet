#!/usr/bin/env python3
"""Fit the held-out chat CE trend of the BIG pool arm from its trainer log.

Reads lens/runs/big_pool_sft.log, takes every "[pool-sft] VAL step <S> | chat CE <CE> | best <B>"
line, and least-squares fits CE vs step (per 1000 steps) on the full history and on
increasing step windows.  Writes lens/runs/BIG-VAL-TREND.json.
"""
import json, math, os, re, sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LOG = os.path.join(ROOT, "lens", "runs", "big_pool_sft.log")
OUT = os.path.join(ROOT, "lens", "runs", "BIG-VAL-TREND.json")
# arm 2 (continuation) has its own trainer log; pass "--log <file> --out <json>" to fit it.
if "--log" in sys.argv:
    LOG = sys.argv[sys.argv.index("--log") + 1]
if "--out" in sys.argv:
    OUT = sys.argv[sys.argv.index("--out") + 1]
PAT = re.compile(r"\[pool-sft\] VAL step (\d+) \| chat CE ([\d.]+) \| best ([\d.]+)")

pts = []
for line in open(LOG, errors="replace"):
    m = PAT.search(line)
    if m:
        pts.append((int(m.group(1)), float(m.group(2)), float(m.group(3))))

if len(pts) < 3:
    sys.exit("not enough VAL points: %d" % len(pts))


def fit(sub):
    n = len(sub)
    xs = [s for s, _, _ in sub]
    ys = [c for _, c, _ in sub]
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    slope = sxy / sxx
    resid = [y - (my + slope * (x - mx)) for x, y in zip(xs, ys)]
    sd_r = math.sqrt(sum(r * r for r in resid) / max(1, n - 2))
    se = sd_r / math.sqrt(sxx)
    mean = my
    sd = math.sqrt(sum((y - my) ** 2 for y in ys) / max(1, n - 1))
    return {
        "n": n,
        "slope_per_1000steps": round(slope * 1000, 6),
        "se": round(se * 1000, 6),
        "t": round(slope / se, 3) if se else None,
        "mean": round(mean, 4),
        "sd": round(sd, 4),
        "first_step": xs[0],
        "last_step": xs[-1],
        "min_ce": min(ys),
        "min_step": xs[ys.index(min(ys))],
    }


out = {"all": fit(pts)}
for lo in (15000, 20000, 25000, 30000, 32500):
    sub = [p for p in pts if p[0] >= lo]
    if len(sub) >= 3:
        out["since_%d" % lo] = fit(sub)

out["latest_ce"] = pts[-1][1]
out["latest_step"] = pts[-1][0]
out["trainer_best_field"] = pts[-1][2]
best_ce = min(c for _, c, _ in pts)
best_step = [s for s, c, _ in pts if c == best_ce][0]
out["best_ce_in_log"] = best_ce
out["best_step_in_log"] = best_step
out["best_logged_at"] = os.path.getmtime(LOG)

json.dump(out, open(OUT, "w"), indent=2)
print(json.dumps(out, indent=2))
