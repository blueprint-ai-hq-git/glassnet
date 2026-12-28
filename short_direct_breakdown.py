#!/usr/bin/env python3
"""short_direct_breakdown.py - which arithmetic does the short-direct set cover?"""
import json
import re

rows = []
with open("data/poolBIG/pool.jsonl", encoding="utf-8") as f:
    for line in f:
        if '"short-direct"' in line:
            rows.append(json.loads(line)["text"])

add = [r for r in rows if "+" in r]
mul = [r for r in rows if " x " in r or "×" in r or "*" in r]
sub = [r for r in rows if "-" in r]
print("short-direct total", len(rows), "| + rows", len(add), "| x rows", len(mul), "| - rows", len(sub))

# small-number addition coverage: parse 'N + M'
pairs = set()
for r in add:
    for m in re.finditer(r"(\d+)\s*\+\s*(\d+)", r):
        pairs.add((int(m.group(1)), int(m.group(2))))
small = sorted(p for p in pairs if p[0] <= 12 and p[1] <= 12)
print("distinct (a,b) addition pairs:", len(pairs), "| with both <=12:", len(small))
print("examples small:", small[:20])
print("is (2,2) in the set?", (2, 2) in pairs, "| (7,8)?", (7, 8) in pairs, "| (12,12)?", (12, 12) in pairs)
# show the rows for (2,2) and (7,8) if any
for r in add:
    if re.search(r"\b2\s*\+\s*2\b", r) or re.search(r"\b7\s*\+\s*8\b", r):
        print("  ROW:", repr(r[:120]))
