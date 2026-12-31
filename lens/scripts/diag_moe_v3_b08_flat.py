#!/usr/bin/env python3
"""Read-only diagnostic: is the MOE-V3 b08 arm learning at all?

Written 2026-12-31 19:2x by the Hermes autopilot wake (CPU-only, nothing trained).
Inputs (read-only):
  part2/runs/moe_v3_b08_train.log
  lens/runs/roll-MOE-V3B08-A/xray.jsonl
Output: prints a report; caller tees it to lens/runs/MOE-V3B08A-FLAT-DIAG.txt
"""
import json
import math
import re
import statistics
import sys

LOG = "part2/runs/moe_v3_b08_train.log"
XRAY = "lens/runs/roll-MOE-V3B08-A/xray.jsonl"
VOCAB = 5656
LN_V = math.log(VOCAB)

step_re = re.compile(r"^step\s+(\d+)\s+\|\s+ce\s+([0-9.]+)")
val_re = re.compile(r"VAL step (\d+) \| val_ce ([0-9.]+) \| best ([0-9.]+)")

ces = []
vals = []
with open(LOG, "r", errors="replace") as f:
    for line in f:
        m = step_re.match(line.strip())
        if m:
            ces.append((int(m.group(1)), float(m.group(2))))
        m = val_re.search(line)
        if m:
            vals.append((int(m.group(1)), float(m.group(2)), float(m.group(3))))

print("=== LOG ===")
print(f"train ce points: {len(ces)}  first step {ces[0][0]} ce {ces[0][1]:.4f}  last step {ces[-1][0]} ce {ces[-1][1]:.4f}")
print(f"ln(V={VOCAB}) uniform baseline = {LN_V:.4f}")
# least-squares slope of ce vs step
xs = [s for s, _ in ces]
ys = [c for _, c in ces]
mx, my = statistics.mean(xs), statistics.mean(ys)
slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
print(f"ce linear slope = {slope:+.6f} per step  -> {slope * 1000:+.3f} per 1000 steps")
print(f"ce mean {my:.4f}  min {min(ys):.4f} (step {xs[ys.index(min(ys))]})  max {max(ys):.4f}")
# mean ce of first 10 vs last 10 points
print(f"mean ce first 10 pts {statistics.mean(ys[:10]):.4f} -> last 10 pts {statistics.mean(ys[-10:]):.4f}")

print("=== VAL ===")
for s, v, b in vals:
    print(f"  step {s:5d} val {v:.4f} best {b:.4f}")
if len(vals) >= 2:
    print(f"val first {vals[0][1]:.4f} -> last {vals[-1][1]:.4f}  delta {vals[-1][1]-vals[0][1]:+.4f}")
    print(f"val drift per 100 steps = {(vals[-1][1]-vals[0][1]) / ((vals[-1][0]-vals[0][0]) / 100):+.4f}")
print(f"val - ln(V) = {vals[-1][1] - LN_V:+.4f}  (positive = worse than uniform)")

print("=== XRAY router drift (direct weight-change witness) ===")
rows = []
with open(XRAY, "r") as f:
    for line in f:
        line = line.strip()
        if line:
            rows.append(json.loads(line))
print(f"xray rows: {len(rows)} steps {[r['step'] for r in rows]}")
if len(rows) >= 2:
    a, b = rows[0], rows[-1]
    for lk in sorted(a["layers"].keys()):
        la, lb = a["layers"][lk], b["layers"][lk]
        dstd = lb["gate_std"] - la["gate_std"]
        dent = lb["router_entropy"] - la["router_entropy"]
        dhits = sum(lb["expert_hits"]) - sum(la["expert_hits"])
        print(f"  {lk}: gate_std {la['gate_std']:.5f}->{lb['gate_std']:.5f} ({dstd:+.5f})  "
              f"entropy {la['router_entropy']:.4f}->{lb['router_entropy']:.4f} ({dent:+.4f})  "
              f"hits_total {sum(la['expert_hits'])}->{sum(lb['expert_hits'])} ({dhits:+d})")
    tot = 0.0
    for lk in a["layers"]:
        tot += abs(b["layers"][lk]["gate_std"] - a["layers"][lk]["gate_std"])
    print(f"sum |d gate_std| over 10 layers, step {a['step']}->{b['step']} = {tot:.6f}")
