#!/usr/bin/env python3
"""probe_format_coverage.py - how many probe questions exist in the <user>/<assistant> TURN format?

Different from probe_coverage.py (substring anywhere): this requires the question to be the
<user> turn of a chat pair followed by an <assistant> answer in the same row - i.e. a row the
model could actually learn "question -> answer" from.
"""
import json
import re
import sys

QS = [
    "hi, how are you today?", "What is your name?", "What is 2 + 2?", "What is 7 + 8?",
    "What is 12 x 12?", "What is the capital of France?", "What is the capital of Japan?",
    "Tell me about dogs", "What colour is the sky?", "How many days are in a week?",
    "Who wrote Romeo and Juliet?", "What is the boiling point of water in Celsius?",
    "What is the square root of 16?", "Thank you", "Good morning", "What do bees make?",
]
POOL = sys.argv[1] if len(sys.argv) > 1 else "data/poolBIG/pool.jsonl"

turn_hits = {q: 0 for q in QS}
ex = {}
n = 0
with open(POOL, encoding="utf-8") as f:
    for line in f:
        n += 1
        try:
            t = json.loads(line).get("text", "")
        except Exception:
            continue
        for q in QS:
            # <user> Q ... <assistant> ...  (tolerate optional '?' spacing)
            p = re.compile(r"<user>\s*" + re.escape(q).replace(r"\ ", r"\s*") + r"\s*<assistant>", re.I)
            m = p.search(t)
            if m:
                turn_hits[q] += 1
                if q not in ex:
                    ex[q] = t[m.start(): m.end() + 60].replace("\n", " ")[:160]

have = sum(1 for q in QS if turn_hits[q] > 0)
for q in QS:
    print("%-48s turn-format hits %4d   %s" % (q[:48], turn_hits[q], (ex.get(q) or "")[:70]))
print("rows %d | probe questions present as a <user>/<assistant> turn: %d/%d" % (n, have, len(QS)))
json.dump({"turn_hits": turn_hits, "have": have, "total": len(QS)},
          open("lens/runs/PROBE-TURN-COVERAGE.json", "w"), indent=1)
