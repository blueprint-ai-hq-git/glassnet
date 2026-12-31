#!/usr/bin/env python3
"""Read-only CPU: pre-registered projection of MOE-V3 b08 A2 val CE at the end of the
15000-step arm, written BEFORE the arm finishes (it is at ~10800/15000).

Sources (read-only): part2/runs/moe_v3_b08_a2_train.log (VAL lines, step lines).
Prints to stdout; caller redirects into lens/runs/.
"""
import os
import re
import statistics

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LOG = os.path.join(ROOT, "part2/runs/moe_v3_b08_a2_train.log")

val_re = re.compile(r"VAL step (\d+) \| val_ce ([0-9.]+) \| best ([0-9.]+)")
step_re = re.compile(r"^step\s+(\d+) \| ce .*?elapsed ([0-9.]+)s")

vals = []
steps = []
with open(LOG, errors="replace") as f:
    for line in f:
        m = val_re.search(line)
        if m:
            vals.append((int(m.group(1)), float(m.group(2))))
        m = step_re.search(line)
        if m:
            steps.append((int(m.group(1)), float(m.group(2))))

print("MOE-V3 b08 A2 lr 3e-2 - val CE projection to step 14999 (read-only, written before the end)")
print("VAL rows: %d | last %d @%d = %.4f | best %.4f"
      % (len(vals), vals[-1][0], vals[-1][0], vals[-1][1], min(v for _, v in vals)))


def ols(xy):
    n = len(xy)
    mx = sum(x for x, _ in xy) / n
    my = sum(y for _, y in xy) / n
    sxx = sum((x - mx) ** 2 for x, _ in xy)
    sxy = sum((x - mx) * (y - my) for x, y in xy)
    b = sxy / sxx
    a = my - b * mx
    resid = [y - (a + b * x) for x, y in xy]
    ss_res = sum(r * r for r in resid)
    ss_tot = sum((y - my) ** 2 for _, y in xy)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    sd = (ss_res / max(1, n - 2)) ** 0.5
    return a, b, r2, sd


for label, cut in (("last 8 windows", 8), ("last 12 windows", 12), ("all windows", len(vals))):
    xy = vals[-cut:]
    a, b, r2, sd = ols(xy)
    pred = a + b * 14999
    print("  fit %-15s steps %d..%d: slope %+.6f /step (%+.4f per 1000) R2 %.4f resid_sd %.4f -> VAL@14999 = %.4f"
          % (label, xy[0][0], xy[-1][0], b, b * 1000, r2, sd, pred))

if len(steps) >= 2:
    st, el = steps[-1]
    last_elapsed = el
    rem = max(0, 14999 - st)
    # rate over the last 2000 steps only
    back = [s for s in steps if s[0] <= st - 2000]
    if back:
        s0, e0 = back[-1]
        sec_per_step = (el - e0) / (st - s0)
    else:
        sec_per_step = el / st
    import datetime
    eta = datetime.datetime.now() + datetime.timedelta(seconds=rem * sec_per_step)
    print("step %d at elapsed %.0f s (%.3f s/step over last %d steps) -> %d steps left, ETA ~%s IST"
          % (st, el, sec_per_step, st - (back[-1][0] if back else 0), rem,
             eta.strftime("%H:%M")))
print("caveat: val is only 16 held-out rows, residual sd above is the honest noise band; "
      "projection is linear and falsifiable at the end-of-arm VAL line.")
