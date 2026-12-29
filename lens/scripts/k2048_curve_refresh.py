#!/usr/bin/env python3
"""Refresh lens/runs/K2048-INTERIM-CURVE.json from the two SFT logs.

Read-only over the logs; only rewrites the interim curve JSON (never a gate).
Scrapes lines of the shape 'VAL step N | held-out chat CE X.XXXX | best Y'.
Only steps present in BOTH logs are kept, so the comparison is matched-step.
"""
import json
import re
import sys

ROOT = "/run/media/yahya/HARD DISK 4/GlassNet"
LOGS = {
    "k1024": f"{ROOT}/lens/runs/clean_sft.log",
    "k2048": f"{ROOT}/lens/runs/k2048_sft.log",
}
OUT = f"{ROOT}/lens/runs/K2048-INTERIM-CURVE.json"
VAL_RE = re.compile(r"VAL step (\d+) \| held-out chat CE ([0-9.]+)")


def scrape(path):
    vals = {}
    with open(path, "r", errors="replace") as f:
        for line in f:
            m = VAL_RE.search(line)
            if m:
                vals[int(m.group(1))] = float(m.group(2))
    return vals


def main():
    a, b = scrape(LOGS["k1024"]), scrape(LOGS["k2048"])
    steps = sorted(set(a) & set(b))
    rows = [
        {"step": s, "k1024": a[s], "k2048": b[s], "diff": round(a[s] - b[s], 4)}
        for s in steps
    ]
    wins = sum(1 for r in rows if r["diff"] > 0)
    out = {
        "written": "2026-12-29 IST",
        "note": "INTERIM matched-step val CE comparison ONLY; the pre-registered gate is final best_val at step 12000 (lens/runs/K2048-PREDICTIONS.txt)",
        "source_k1024": "lens/runs/clean_sft.log",
        "source_k2048": "lens/runs/k2048_sft.log",
        "n_matched_steps": len(rows),
        "k2048_lower_at": wins,
        "latest": rows[-1] if rows else None,
        "rows": rows,
    }
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({k: out[k] for k in ("n_matched_steps", "k2048_lower_at", "latest")}))
    print("rows written to", OUT)


if __name__ == "__main__":
    sys.exit(main())
