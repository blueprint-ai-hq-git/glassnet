#!/usr/bin/env python3
"""Read-only CPU analysis: does the routing collapse in MOE-V3 b08 A2 actually cost
validation loss, now that the arm has run ~2400 more steps past the 21:02 reading
(val 6.6479 @6099 -> now ~6.15)?

Sources (read-only):
  lens/runs/roll-MOE-V3B08-A2/xray.jsonl      per-val-window per-layer routing X-Ray
  part2/runs/moe_v3_b08_a2_train.log          VAL lines
Prints a report to stdout; caller redirects to lens/runs/.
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

print("MOE-V3 b08 A2 (lr 3e-2): routing collapse vs val quality - read-only")
print("xray rows %d (steps %d..%d) | val rows %d (steps %d..%d)"
      % (len(rows), rows[0]["step"], rows[-1]["step"],
         len(vals), vals[0][0], vals[-1][0]))
print("aligned 1:1 by index: %s" % (len(rows) == len(vals)
      and all(r["step"] == v[0] for r, v in zip(rows, vals))))

best = min(v[2] for v in vals)
print("\nVAL first %.4f @%d -> latest %.4f @%d | best %.4f | uniform ln(5656)=8.6405"
      % (vals[0][1], vals[0][0], vals[-1][1], vals[-1][0], best))

print("\nVAL series, last 12 rows (step, val_ce, delta):")
for i in range(max(0, len(vals) - 12), len(vals)):
    d = vals[i][1] - vals[i - 1][1] if i else 0.0
    print("  %5d  %.4f  %+.4f" % (vals[i][0], vals[i][1], d))

# mean active experts per layer per window, and per-layer first->last
layers = sorted(rows[-1]["layers"].keys())
n = rows[-1]["n_experts"]
act_mean = [sum(r["layers"][l]["active_experts"] for l in layers) / len(layers) for r in rows]
ent_mean = [sum(r["layers"][l]["router_entropy"] for l in layers) / len(layers) for r in rows]

print("\nPer-layer active experts/16 and router entropy: first window(%d) -> last(%d)"
      % (rows[0]["step"], rows[-1]["step"]))
for l in layers:
    a0, a1 = rows[0]["layers"][l]["active_experts"], rows[-1]["layers"][l]["active_experts"]
    e0, e1 = rows[0]["layers"][l]["router_entropy"], rows[-1]["layers"][l]["router_entropy"]
    m0 = rows[0]["layers"][l]["mem_frac"]
    m1 = rows[-1]["layers"][l]["mem_frac"]
    print("  %4s active %2d->%2d  entropy %.4f->%.4f  mem_frac %.4f->%.4f"
          % (l, a0, a1, e0, e1, m0, m1))

print("\nmean active experts/layer: first %.2f -> last %.2f | min %.2f max %.2f"
      % (act_mean[0], act_mean[-1], min(act_mean), max(act_mean)))
print("mean router entropy:       first %.4f -> last %.4f" % (ent_mean[0], ent_mean[-1]))

# dead slots now (last 6 windows)
W = 6
tail = rows[-W:]
dead_slots = 0
for l in layers:
    acc = [0] * n
    for r in tail:
        for i, c in enumerate(r["layers"][l]["expert_hits"]):
            acc[i] += c
    dead_slots += sum(1 for c in acc if c == 0)
slots = len(layers) * n
last_unused = sum(1 for l in layers for c in rows[-1]["layers"][l]["expert_hits"] if c == 0)
print("\nslots unused in LAST window: %d/%d (%.1f%%) | zero hits across last %d windows: %d/%d (%.1f%%)"
      % (last_unused, slots, 100.0 * last_unused / slots, W, dead_slots, slots,
         100.0 * dead_slots / slots))


def spearman(x, y):
    def ranks(a):
        order = sorted(range(len(a)), key=lambda i: a[i])
        rk = [0.0] * len(a)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and a[order[j + 1]] == a[order[i]]:
                j += 1
            avg = (i + j) / 2.0 + 1.0
            for k in range(i, j + 1):
                rk[order[k]] = avg
            i = j + 1
        return rk
    rx, ry = ranks(x), ranks(y)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return num / den if den else float("nan")


yv = [v[1] for v in vals]
if len(yv) == len(act_mean) and len(yv) > 3:
    rho_act = spearman(act_mean, yv)
    rho_ent = spearman(ent_mean, yv)
    rho_step = spearman([v[0] for v in vals], yv)
    print("\nSpearman over all %d windows: active-vs-val %+.3f | entropy-vs-val %+.3f | step-vs-val %+.3f"
          % (len(yv), rho_act, rho_ent, rho_step))
    print("(step-vs-val is the confound: both routing and loss drift with time, so a "
          "nonzero active-vs-val rank rho mostly reflects that both move monotonically.)")

# second half only: among windows 6000..end where collapse is already deep, does more
# collapse still track worse val?
idx = [i for i, v in enumerate(vals) if v[0] >= 6000]
if len(idx) > 5:
    rho_a2 = spearman([act_mean[i] for i in idx], [yv[i] for i in idx])
    print("windows with step>=6000 (%d of them, active %.2f..%.2f): active-vs-val rho %+.3f"
          % (len(idx), min(act_mean[i] for i in idx), max(act_mean[i] for i in idx), rho_a2))

# checkpoints on disk
ck = os.path.join(ROOT, "lens/runs/roll-MOE-V3B08-A2")
print("\ncheckpoints in %s:" % ck)
for fn in sorted(os.listdir(ck)):
    p = os.path.join(ck, fn)
    if os.path.isfile(p):
        print("  %-14s %12d B  mtime %s" % (fn, os.path.getsize(p),
              __import__("time").strftime("%H:%M:%S", __import__("time").localtime(os.path.getmtime(p)))))
