#!/usr/bin/env python3
"""short_direct_sample.py - what is actually in the 1,555 'short-direct' rows?"""
import json
import random

random.seed(0)
rows = []
with open("data/poolBIG/pool.jsonl", encoding="utf-8") as f:
    for line in f:
        if '"short-direct"' in line:
            rows.append(json.loads(line))
print("short-direct rows:", len(rows))
have_q = sorted({r["text"].split("\n")[0][:60] for r in rows})[:40]
for s in have_q[:25]:
    print("   ", repr(s))
nums = [r for r in rows if " + " in r["text"] or " x " in r["text"]]
print("rows with + or x:", len(nums))
for r in nums[:10]:
    print("  ARITH:", repr(r["text"][:120]))
