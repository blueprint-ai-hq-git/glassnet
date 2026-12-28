#!/usr/bin/env python3
"""check_queue.py - what the driver will pick next (read-only, same rule as the driver).

The driver takes the FIRST item in lens/runs/QUEUE-MACHINE.txt whose done-marker file is
ABSENT. This prints every pending item in order so we can see that the twin is queued
behind bigpool2 and that nothing earlier is accidentally still pending.
"""
import os
import sys

ROOT = "/run/media/yahya/HARD DISK 4/GlassNet"
q = os.path.join(ROOT, "lens/runs/QUEUE-MACHINE.txt")
pend = []
for line in open(q, encoding="utf-8"):
    s = line.rstrip("\n")
    if not s or s.startswith("#"):
        continue
    parts = s.split("|")
    script = parts[0]
    label = parts[1] if len(parts) > 1 else ""
    marker = parts[2] if len(parts) > 2 else ""
    if marker and os.path.exists(os.path.join(ROOT, marker)):
        continue
    pend.append((script, label, marker, os.path.exists(os.path.join(ROOT, script))))
print("pending items (driver order):")
for p in pend:
    print("  %-42s label=%-14s marker=%-30s script_exists=%s" % p)
if pend:
    print("NEXT PICK:", pend[0][0], "|", pend[0][1])
    print("exists script:", os.path.exists(os.path.join(ROOT, pend[0][0])),
          "| marker absent:", not os.path.exists(os.path.join(ROOT, pend[0][2])))
