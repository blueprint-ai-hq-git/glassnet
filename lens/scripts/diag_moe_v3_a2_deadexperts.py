#!/usr/bin/env python3
"""Read-only CPU analysis: how many expert slots in the running MOE-V3 b08 A2 arm
have gone UNUSED (zero token visits) as routing concentrates.

Reads only lens/runs/roll-MOE-V3B08-A2/xray.jsonl and part2/runs/moe_v3_b08_a2_train.log.
Prints nothing except a report on stdout (caller redirects to lens/runs/).
"""
import json
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LOG = os.path.join(ROOT, "part2/runs/moe_v3_b08_a2_train.log")
XR = os.path.join(ROOT, "lens/runs/roll-MOE-V3B08-A2/xray.jsonl")

val_re = re.compile(r"VAL step (\d+) \| val_ce ([0-9.]+) \| best ([0-9.]+)")

rows = [json.loads(l) for l in open(XR) if l.strip()]
vals = []
with open(LOG, errors="replace") as f:
    for line in f:
        m = val_re.search(line)
        if m:
            vals.append((int(m.group(1)), float(m.group(2)), float(m.group(3))))

print("MOE-V3 b08 A2 (lr 3e-2) dead/unused expert slots - read-only, xray.jsonl + train log")
print("xray rows: %d  steps %d..%d" % (len(rows), rows[0]["step"], rows[-1]["step"]))

if vals:
    print("\nVAL (last 10 rows): " + "  ".join("%d %.4f" % (s, v) for s, v, _ in vals[-10:]))
    best = min(v[2] for v in vals)
    print("best val %.4f | latest val %.4f @step %d | uniform ln(5656)=8.6405"
          % (best, vals[-1][1], vals[-1][0]))

WINDOW = 6
tail = rows[-WINDOW:]
first, last = rows[0], rows[-1]
n_experts = last["n_experts"]

print("\nPer-layer expert slots with ZERO token visits in each single xray window")
print("layer | first(%d) unused | last(%d) unused | unused across all last %d windows | active(first->last)"
      % (first["step"], last["step"], WINDOW))
tot_last_unused = 0
tot_all_dead = 0
for lname in sorted(last["layers"].keys()):
    h0 = first["layers"][lname]["expert_hits"]
    hl = last["layers"][lname]["expert_hits"]
    acc = [0] * n_experts
    for r in tail:
        for i, c in enumerate(r["layers"][lname]["expert_hits"]):
            acc[i] += c
    u0 = sum(1 for c in h0 if c == 0)
    ul = sum(1 for c in hl if c == 0)
    dead = sum(1 for c in acc if c == 0)
    tot_last_unused += ul
    tot_all_dead += dead
    print("%5s | %2d/%d | %2d/%d | %2d/%d | %d -> %d"
          % (lname, u0, n_experts, ul, n_experts, dead, n_experts,
             first["layers"][lname]["active_experts"], last["layers"][lname]["active_experts"]))

slots = len(last["layers"]) * n_experts
print("\nTOTAL expert slots: %d | unused in the last window: %d (%.1f%%) | zero hits across all last %d windows: %d (%.1f%%)"
      % (slots, tot_last_unused, 100.0 * tot_last_unused / slots,
         WINDOW, tot_all_dead, 100.0 * tot_all_dead / slots))

print("\nLast-window expert_hits per layer (token-slot samples):")
for lname in sorted(last["layers"].keys()):
    print("  %s %s  mem_frac %.4f active %d/16 entropy %.4f"
          % (lname, last["layers"][lname]["expert_hits"],
             last["layers"][lname]["mem_frac"], last["layers"][lname]["active_experts"],
             last["layers"][lname]["router_entropy"]))

# memorize vs generalize share of visits in the last window
mem = sum(r["layers"][l]["memorize_hits"] for r in tail for l in r["layers"])
gen = sum(r["layers"][l]["generalize_hits"] for r in tail for l in r["layers"])
print("\nlast %d windows: memorize hits %d, generalize hits %d -> mem share %.3f"
      % (WINDOW, mem, gen, mem / max(1, mem + gen)))
