#!/usr/bin/env python3
"""probe_coverage.py - are the 16 probe questions actually IN the training pool?

Read-only over data/poolBIG/pool.jsonl. For each probe question used by probe_chat.py:
count rows that contain the question text, and show one hit snippet if there is one.
Writes lens/runs/PROBE-COVERAGE.json and prints a table.

Why: the chat line answers 0/16 exact. This says whether that is a data hole (the question
is never seen) or a reasoning failure (the question is seen, the answer is wrong).
"""
import json
import sys

QS = [
    "hi, how are you today?",
    "What is your name?",
    "What is 2 + 2?",
    "What is 7 + 8?",
    "What is 12 x 12?",
    "What is the capital of France?",
    "What is the capital of Japan?",
    "Tell me about dogs",
    "What colour is the sky?",
    "How many days are in a week?",
    "Who wrote Romeo and Juliet?",
    "What is the boiling point of water in Celsius?",
    "What is the square root of 16?",
    "Thank you",
    "Good morning",
    "What do bees make?",
]

POOL = sys.argv[1] if len(sys.argv) > 1 else "data/poolBIG/pool.jsonl"
hits = {q: 0 for q in QS}
example = {q: None for q in QS}
n = 0
with open(POOL, encoding="utf-8") as f:
    for line in f:
        n += 1
        low = line.lower()
        for q in QS:
            if q.lower() in low:
                hits[q] += 1
                if example[q] is None:
                    i = low.find(q.lower())
                    example[q] = line[max(0, i - 30): i + len(q) + 80].replace("\\n", " ")[:200]

out = {"pool": POOL, "rows": n, "questions": []}
covered = 0
for q in QS:
    ok = hits[q] > 0
    covered += ok
    out["questions"].append({"q": q, "hits": hits[q], "example": example[q]})
    print("%-46s hits %5d   %s" % (q[:46], hits[q], (example[q] or "")[:90]))
out["covered"] = covered
out["total"] = len(QS)
print("rows", n, "| probe questions with >=1 hit in the pool: %d/%d" % (covered, len(QS)))
json.dump(out, open("lens/runs/PROBE-COVERAGE.json", "w"), indent=1)
print("saved lens/runs/PROBE-COVERAGE.json")
