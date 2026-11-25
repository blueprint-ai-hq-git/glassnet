#!/usr/bin/env python3
"""Move prose lines out of lens/runs/QUEUE.txt into lens/runs/QUEUE-QUARANTINE.txt.
Keeps the evidence, writes nothing else. Exit 0 if a change was made, 3 if the queue was already clean."""
import os, sys

q = "lens/runs/QUEUE.txt"
qua = "lens/runs/QUEUE-QUARANTINE.txt"
hdr = [
 "# QUARANTINED 2026-11-25 16:41 by the autonomous worker.",
 "# WHAT IT IS: a truncated sentence from PLAN.md that ended up as LINE 1 of lens/runs/QUEUE.txt - not a command.",
 "# WHAT IT DID: every ~360 s a launcher ran it as `taskset -c 0,1 nice -n 19 ionice -c3 <this sentence>`; bash died with",
 '#   "syntax error near unexpected token `(\'" (status 2/INVALIDARGUMENT) and the line was restored at the queue front,',
 "#   so it retried forever (units glassnet-q-39697646-155927 ... 163510).",
 "# KEPT, NOT DELETED: it is the only record of how the corruption looked.",
]
note = [
 "# FORMAT RULE (2026-11-25): this file is MACHINE-READABLE ONLY. Allowed line types: blank, '#comment',",
 "#   and 'path/to/existing_script.sh|label|done_marker'. Prose belongs in lens/runs/QUEUE-NOTES.md.",
 "#   Enforced by lens/scripts/check_queue_format.py - it fails if any non-comment line does not name an existing script.",
]
import re
PATHISH = re.compile(r"[A-Za-z0-9_./-]+\.(?:sh|py)\b")

lines = open(q, errors="replace").read().split("\n")
keep, moved = [], []
for ln in lines:
    s = ln.strip()
    if s and not s.startswith("#"):
        cands = PATHISH.findall(s)
        if not any(os.path.isfile(c) for c in cands):
            moved.append(s)
            continue
    keep.append(ln)

if not moved:
    print("QUEUE already clean - nothing moved")
    sys.exit(3)

with open(qua, "a") as f:
    if os.path.getsize(qua) == 0:
        f.write("\n".join(hdr) + "\n")
    for m in moved:
        f.write(m + "\n")
with open(q, "w") as f:
    f.write("\n".join(note + keep))
print(f"moved {len(moved)} prose line(s) to {qua}")
for m in moved:
    print("  MOVED: " + m[:140])
sys.exit(0)
