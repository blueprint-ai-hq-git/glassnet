#!/usr/bin/env python3
"""QUEUE FORMAT GATE (2026-11-25). One file, one format: a queue file may only contain comments, blank
lines, and lines that name an EXISTING script. Anything else is prose that some launcher will try to
execute as a command.

Why it exists (measured, not guessed): lens/runs/QUEUE.txt line 1 was a truncated PLAN.md sentence
("state: PARTIAL, and the IMAGE half is now CLOSED BY MEASUREMENT (2026-11-14). The readable image...")
and a launcher ran it as `taskset -c 0,1 nice -n 19 ionice -c3 <sentence>` every ~360 s. bash died with
"syntax error near unexpected token `('" (status 2/INVALIDARGUMENT) and the line was put back at the
front of the queue, so it retried forever.

This gate can fail: it reports the offending text of every bad line and exits 1.
usage: python3 lens/scripts/check_queue_format.py [--quiet]
"""
import os, re, sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FILES = ["lens/runs/QUEUE.txt", "lens/runs/QUEUE-MACHINE.txt"]
PATHISH = re.compile(r"[A-Za-z0-9_./-]+\.(?:sh|py)\b")

def check(rel):
    offenders, total = [], 0
    path = os.path.join(ROOT, rel)
    if not os.path.isfile(path):
        return offenders, total, "MISSING"
    with open(path, "r", errors="replace") as fh:
        for lineno, raw in enumerate(fh, 1):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            total += 1
            cands = PATHISH.findall(line)
            if not any(os.path.isfile(os.path.join(ROOT, c)) for c in cands):
                offenders.append((lineno, line))
    return offenders, total, "OK"

bad = 0
for rel in FILES:
    off, total, state = check(rel)
    if state == "MISSING":
        print(f"{rel}: MISSING (skipped)")
        continue
    print(f"{rel}: {total} non-comment line(s), {len(off)} offender(s)")
    for lineno, text in off:
        print(f"  OFFENDER {rel}:{lineno}  {text[:150]}")
    bad += len(off)

print(("OUTCOME: QUEUE_FORMAT_PASS - every non-comment line names an existing script (offenders=0)"
      if bad == 0 else
      f"OUTCOME: QUEUE_FORMAT_FAIL - {bad} line(s) would be executed as prose (offenders={bad})"))
sys.exit(0 if bad == 0 else 1)
