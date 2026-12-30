#!/usr/bin/env python3
"""anscov_wide_seeds.py - cross-seed summary of the WIDE (1..20) answer-coverage arm.

Reads the per-seed gate JSONs written by anscov2{,_s2,_s3}_gate.py and prints one
table with mean and population std (3-seed house rule) over whatever seeds have
finished. Read-only: never writes or changes a result, only reports.

Usage: python3 lens/scripts/anscov_wide_seeds.py
"""
import json
import math
import os

ROOT = "/run/media/yahya/HARD DISK 4/GlassNet"
os.chdir(ROOT)

SEEDS = [
    (1, "lens/runs/ANSCOV2-GATE.json"),
    (2, "lens/runs/ANSCOV2-S2-GATE.json"),
    (3, "lens/runs/ANSCOV2-S3-GATE.json"),
]


def rows_from(doc):
    ar = doc.get("arith") or {}
    g = ar.get("groups") or {}
    pr = doc.get("probe") or {}
    sp = doc.get("speech") or {}
    return {
        "verdict": doc.get("verdict", "?"),
        "A_stop": sp.get("stop_by_eos"),
        "A_loops": sp.get("loops"),
        "B_probe": pr.get("exact_count"),
        "C_interp": (g.get("interp") or {}).get("exact"),
        "D_table20": (g.get("table20") or {}).get("exact"),
        "D_extrap": (g.get("extrap") or {}).get("exact"),
        "step": ar.get("step"),
    }


loaded = []
missing = []
for seed, path in SEEDS:
    if not os.path.exists(path):
        missing.append((seed, path))
        continue
    doc = json.load(open(path))
    loaded.append((seed, rows_from(doc), doc.get("clauses") or {}))

if not loaded:
    print("NO SEEDS FINISHED YET (missing: %s)" % ", ".join(p for _, p in missing))
    raise SystemExit(0)

cols = ["verdict", "A_stop", "A_loops", "B_probe", "C_interp", "D_table20", "D_extrap", "step"]
print("WIDE (1..20) ANSWER-COVERAGE ARM - cross-seed table")
print("  source: per-seed GATE json (pre-registered: A speech 4/5 stop & <=1/5 loops,"
      " B probe >=5/11, C interp >=2/10)")
print()
print("seed | " + " | ".join("%-9s" % c for c in cols))
print("-----+" + "+".join("-" * 11 for _ in cols))
for seed, r, _ in loaded:
    print("  %d  | " % seed + " | ".join("%-9s" % ("-" if r[c] is None else r[c]) for c in cols))

numeric = [c for c in cols if c != "verdict"]
if len(loaded) >= 2:
    print()
    print("mean (n=%d) and population std:" % len(loaded))
    for c in numeric:
        vals = [r[c] for _, r, _ in loaded if isinstance(r[c], (int, float))]
        if not vals:
            continue
        m = sum(vals) / len(vals)
        sd = math.sqrt(sum((v - m) ** 2 for v in vals) / len(vals))
        print("  %-9s mean %.3f  std %.3f  over [%s]"
              % (c, m, sd, ", ".join(str(v) for v in vals)))
    n_pass = sum(1 for _, r, _ in loaded if r["verdict"] == "PASS")
    print("  PASS %d/%d" % (n_pass, len(loaded)))
else:
    print()
    print("only %d seed finished - no mean/std until seed 2 lands (house rule)." % len(loaded))

if missing:
    print()
    print("PENDING: " + ", ".join("seed %d (%s)" % (s, p) for s, p in missing))
