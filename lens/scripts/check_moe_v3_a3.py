#!/usr/bin/env python3
"""Read-only check of MOE-V3 b08 arm A3 (continued from A2 at lr 1e-2).

Parses part2/runs/moe_v3_b08_a3_train.log + lens/runs/roll-MOE-V3B08-A3 and
prints: resume point, first/latest VAL, best, step rate, peak VRAM, nan count,
checkpoint sizes, xray rows. Writes lens/runs/MOE-V3B08A3-CHECK.txt.
"""
import os, re, json, sys, time

ROOT = "/run/media/yahya/HARD DISK 4/GlassNet"
LOG = os.path.join(ROOT, "part2/runs/moe_v3_b08_a3_train.log")
OUT = os.path.join(ROOT, "lens/runs/MOE-V3B08A3-CHECK.txt")
CK = os.path.join(ROOT, "lens/runs/roll-MOE-V3B08-A3")

txt = open(LOG, errors="replace").read()
lines = txt.splitlines()

resume = [l for l in lines if "RESUMED" in l]
vals = []  # (step, val_ce)
for l in lines:
    m = re.search(r"VAL step (\d+) \| val_ce ([0-9.]+)", l)
    if m:
        vals.append((int(m.group(1)), float(m.group(2))))
steps = []  # (step, elapsed, tok_s, vram, peak)
for l in lines:
    m = re.match(r"step\s+(\d+) \| ce [^|]+ \| tok/s\s+([0-9.]+) \| vram ([0-9.]+) GiB \(peak ([0-9.]+)\).*elapsed ([0-9.]+)s", l)
    if m:
        steps.append((int(m.group(1)), float(m.group(5)), float(m.group(2)), float(m.group(3)), float(m.group(4))))
nans = sum(1 for l in lines if "nan" in l.lower())
hdr = [l for l in lines if l.startswith("[moe-v3] preset")]

out = []
out.append("MOE-V3 b08 A3 CHECK  " + time.strftime("%Y-%m-%d %H:%M:%S IST"))
out.append("log: " + LOG)
if hdr:
    out.append("header: " + hdr[0])
out.append("resume line: " + (resume[0] if resume else "NONE"))
if vals:
    best = min(v for _, v in vals)
    out.append("VAL rows: %d | first %d @%.4f | latest %d @%.4f | best %.4f" % (
        len(vals), vals[0][0], vals[0][1], vals[-1][0], vals[-1][1], best))
    # beats A2 final best?
    out.append("vs A2 best 5.1859: latest %s (%+.4f)" % (
        "BEATS" if vals[-1][1] < 5.1859 else "behind", vals[-1][1] - 5.1859))
else:
    out.append("VAL rows: 0")
if len(steps) >= 2:
    s0, s1 = steps[0], steps[-1]
    dstep = s1[0] - s0[0]
    dt = s1[1] - s0[1]
    sec_per_step = dt / dstep if dstep else float("nan")
    peak = max(s[4] for s in steps)
    inst = s1[2]
    out.append("steps logged: %d (%d..%d) | last elapsed %.1fs | %.3f s/step avg | instant %.1f tok/s | peak vram %.3f GiB" % (
        len(steps), s0[0], s1[0], s1[1], sec_per_step, inst, peak))
else:
    out.append("steps logged: %d" % len(steps))
out.append("nan mentions: %d" % nans)
for name in ("best.pt", "latest.pt", "final.pt"):
    p = os.path.join(CK, name)
    if os.path.exists(p):
        out.append("%s: %d bytes mtime %s" % (name, os.path.getsize(p), time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(os.path.getmtime(p)))))
xr = os.path.join(CK, "xray.jsonl")
if os.path.exists(xr):
    out.append("xray.jsonl: %d lines, %d bytes" % (sum(1 for _ in open(xr)), os.path.getsize(xr)))
    last = json.loads(open(xr).read().splitlines()[-1])
    out.append("xray last: " + json.dumps(last)[:300])

res = "\n".join(out) + "\n"
open(OUT, "w").write(res)
sys.stdout.write(res)
