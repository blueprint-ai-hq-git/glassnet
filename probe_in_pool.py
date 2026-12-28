#!/usr/bin/env python3
"""probe_in_pool.py - do the probe questions exist in the training pool, with right answers?

Read-only. For each probe question, prints hit count and 3 example rows (text snippet around
the question) so a wrong answer can be told apart from a missing-data hole.
"""
import json
import sys

POOL = sys.argv[1] if len(sys.argv) > 1 else "data/poolBIG/pool.jsonl"
QS = ["What is 2 + 2", "What is 7 + 8", "What is 12 x 12",
      "What is the capital of France", "What is the capital of Japan",
      "Who wrote Romeo and Juliet", "How many days are in a week",
      "What is the boiling point of water", "What is the square root of 16",
      "What do bees make"]
MAX_SHOW = 3
shown = {q: 0 for q in QS}
hits = {q: 0 for q in QS}
n = 0
with open(POOL, encoding="utf-8") as f:
    for line in f:
        n += 1
        for q in QS:
            i = line.find(q)
            if i >= 0:
                hits[q] += 1
                if shown[q] < MAX_SHOW:
                    try:
                        t = json.loads(line)["text"]
                    except Exception:
                        t = line
                    j = t.find(q)
                    shown[q] += 1
                    print("[%s] ...%s..." % (q, t[max(0, j - 40): j + 140].replace("\n", " ")))
print("rows scanned:", n)
for q in QS:
    print("%-34s hits %5d" % (q, hits[q]))
