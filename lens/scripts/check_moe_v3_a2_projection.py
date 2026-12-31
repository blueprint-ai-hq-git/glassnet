#!/usr/bin/env python3
"""Read-only CPU: score the pre-registered end-of-arm projection of MOE-V3 b08 A2
(val_ce @14999 in 4.8-4.9, from the last-8 fit over steps 10099..10799, written at
STATUS.md 2026-12-31 22:33) against the VAL lines that have landed SINCE.

Nothing is refitted on the new rows: the line is rebuilt from the OLD fit window
only, then extrapolated to every newer VAL step, and the residual
(actual - predicted) is reported per step. The final verdict on 14999 stays open.

Source (read-only): part2/runs/moe_v3_b08_a2_train.log
"""
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LOG = os.path.join(ROOT, "part2/runs/moe_v3_b08_a2_train.log")

val_re = re.compile(r"VAL step (\d+) \| val_ce ([0-9.]+) \| best ([0-9.]+)")
step_re = re.compile(r"^step\s+(\d+) \| ce .*?elapsed ([0-9.]+)s")

vals, steps = [], []
with open(LOG, errors="replace") as f:
    for line in f:
        m = val_re.search(line)
        if m:
            vals.append((int(m.group(1)), float(m.group(2))))
        m = step_re.search(line)
        if m:
            steps.append((int(m.group(1)), float(m.group(2))))

# the pre-registered fit window, fixed before any of the new rows existed
FIT_LO, FIT_HI = 10099, 10799
fit = [(s, v) for s, v in vals if FIT_LO <= s <= FIT_HI]
n = len(fit)
mx = sum(s for s, _ in fit) / n
my = sum(v for _, v in fit) / n
sxx = sum((s - mx) ** 2 for s, _ in fit)
sxy = sum((s - mx) * (v - my) for s, v in fit)
b = sxy / sxx
a = my - b * mx
resid = [v - (a + b * s) for s, v in fit]
sd = (sum(r * r for r in resid) / max(1, n - 2)) ** 0.5

print("MOE-V3 b08 A2 - was the pre-registered end-of-arm projection on track?")
print("fit window steps %d..%d (%d VAL rows): slope %+.6f/step (%.4f per 1000) resid_sd %.4f"
      % (FIT_LO, FIT_HI, n, b, b * 1000, sd))
print("projection written 22:33 IST: last-8 fit -> VAL@14999 = %.4f, arm right if final VAL lands 4.8-4.9" % (a + b * 14999))
print()

new = [(s, v) for s, v in vals if s > FIT_HI]
print("VAL rows since the fit window: %d" % len(new))
print(" step   actual  predicted   actual-pred  z(sd)")
zs = []
for s, v in new:
    p = a + b * s
    z = (v - p) / sd if sd > 0 else float("nan")
    zs.append(z)
    print("%6d  %6.4f   %6.4f    %+7.4f   %+6.2f" % (s, v, p, v - p, z))

if new:
    print()
    print("mean actual-pred %+.4f over %d rows | mean z %+.2f | min z %+.2f | max z %+.2f"
          % (sum(v - (a + b * s) for s, v in new) / len(new), len(new),
             sum(zs) / len(zs), min(zs), max(zs)))
    last_s, last_v = new[-1]
    print("latest VAL @%d = %.4f vs the 14999 prediction %.4f -> %.4f still to go on the line"
          % (last_s, last_v, a + b * 14999, last_v - (a + b * 14999)))
    print("best so far: %.4f" % min(v for _, v in vals))

if steps:
    st, el = steps[-1]
    rem = max(0, 14999 - st)
    back = [s for s in steps if s[0] <= st - 2000]
    if back:
        s0, e0 = back[-1]
        sps = (el - e0) / (st - s0)
        span = st - s0
    else:
        sps, span = el / st, st
    import datetime
    eta = datetime.datetime.now() + datetime.timedelta(seconds=rem * sps)
    print("progress: step %d/15000, %.3f s/step over last %d steps -> %d left, ETA ~%s IST"
          % (st, sps, span, rem, eta.strftime("%H:%M")))

print()
print("read: a value inside the residual band (|z| <= 2) means the constant-slope line is still doing the work;")
print("a run of negative z means the arm is beating the line early; a run of positive z means the slope is already flattening.")
print("The pre-registered verdict is scored only on the final VAL line at step 14999 (4.8-4.9 = right, >= 5.2 = slope decelerating).")
