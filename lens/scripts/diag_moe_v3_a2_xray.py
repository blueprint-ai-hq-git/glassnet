#!/usr/bin/env python3
"""Read-only CPU analysis of the running MOE-V3 b08 A2 arm (lr 3e-2).

Reads only part2/runs/moe_v3_b08_a2_train.log and lens/runs/roll-MOE-V3B08-A2/xray.jsonl
and prints: VAL history + per-100-step drops, nan/inf count, and per-layer routing
drift (active experts, entropy, mem_frac) from the first to the latest XRAY row.
Writes nothing except stdout.
"""
import json
import os
import re
import statistics

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LOG = os.path.join(ROOT, "part2/runs/moe_v3_b08_a2_train.log")
XR = os.path.join(ROOT, "lens/runs/roll-MOE-V3B08-A2/xray.jsonl")

val_re = re.compile(r"VAL step (\d+) \| val_ce ([0-9.]+) \| best ([0-9.]+)")
ce_re = re.compile(r"step\s+(\d+) \| ce ([0-9.infnan]+) \| tok/s\s+([0-9.]+)")

vals, ces, toks, bad = [], [], [], 0
last_step = None
with open(LOG, errors="replace") as f:
    for line in f:
        m = val_re.search(line)
        if m:
            vals.append((int(m.group(1)), float(m.group(2)), float(m.group(3))))
        m = ce_re.search(line)
        if m:
            last_step = int(m.group(1))
            try:
                v = float(m.group(2))
            except ValueError:
                bad += 1
                continue
            if v != v or v == float("inf"):
                bad += 1
                continue
            ces.append((last_step, v))
            toks.append(float(m.group(3)))
        if "nan" in line.lower() or "inf" in line.lower():
            if "nan/" not in line.lower():
                pass

print(f"log={LOG}")
print(f"last_train_step={last_step} n_val_rows={len(vals)} n_ce_rows={len(ces)} bad_ce={bad}")
if vals:
    print(f"VAL first: step {vals[0][0]} ce {vals[0][1]:.4f}")
    print(f"VAL last : step {vals[-1][0]} ce {vals[-1][1]:.4f} best {vals[-1][2]:.4f}")
    drops = [round(vals[i + 1][1] - vals[i][1], 4) for i in range(len(vals) - 1)]
    print("VAL per-checkpoint delta (ce[i+1]-ce[i]):")
    for i in range(len(vals) - 1):
        print(f"  {vals[i][0]}->{vals[i+1][0]}  {vals[i][1]:.4f}->{vals[i+1][1]:.4f}  d={drops[i]:+.4f}")
    step = 100 if len(vals) > 1 and abs(vals[1][0] - vals[0][0]) == 100 else None
    if step and len(drops) >= 2:
        print(f"best checkpoint = step {vals[-1][0]} ce {vals[-1][2]:.4f}")
if ces:
    tail = ces[-8:]
    print("TRAIN ce last 8 rows: " + " ".join(f"{s}:{v:.4f}" for s, v in tail))
    if toks:
        print(f"tok/s median(last 20) = {statistics.median(toks[-20:]):.1f}")
    print(f"uniform ln(5656) = {__import__('math').log(5656):.4f}")

rows = []
with open(XR) as f:
    for line in f:
        line = line.strip()
        if line:
            rows.append(json.loads(line))
print(f"\nxray rows={len(rows)} steps={[r['step'] for r in rows]}")

def layer_stats(r):
    out = {}
    for lname, d in r.get("layers", {}).items():
        out[lname] = (d.get("active_experts"), d.get("router_entropy"), d.get("mem_frac"))
    return out

if len(rows) >= 2:
    a, b = layer_stats(rows[0]), layer_stats(rows[-1])
    print(f"\nper-layer drift step {rows[0]['step']} -> {rows[-1]['step']}  (active/16, router_entropy, mem_frac)")
    for lname in sorted(a, key=lambda s: int(s[1:])):
        if lname in b:
            print(f"  {lname}: active {a[lname][0]} -> {b[lname][0]}  "
                  f"entropy {a[lname][1]:.4f} -> {b[lname][1]:.4f}  "
                  f"mem_frac {a[lname][2]:.4f} -> {b[lname][2]:.4f}")
    # mean active experts across layers
    ma = statistics.mean(x[0] for x in a.values())
    mb = statistics.mean(x[0] for x in b.values())
    print(f"mean active experts/layer: {ma:.2f} -> {mb:.2f}")
    # latest expert hit distribution for L0
    l0 = rows[-1]["layers"].get("L0", {})
    if "expert_hits" in l0:
        print(f"latest L0 expert_hits (16 experts, 0-7 mem, 8-15 gen): {l0['expert_hits']}")
