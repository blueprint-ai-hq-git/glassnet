"""check_val_overlap.py - do the 16 held-out val rows appear inside data/poolBIG?

If they do, the val CE on the big-pool run would be contaminated (the model would be
scored on rows it has trained on). Read-only, writes a short report.
"""
import json

TRACK_OF = {"smol-magpie-ultra": "chat", "oasst2": "chat",
            "orca-math": "math", "openwebtext": "book"}
vchat = []
for line in open("data/pool10M/pool.jsonl", encoding="utf-8"):
    o = json.loads(line)
    if TRACK_OF.get(o["src"]) == "chat":
        vchat.append(o["text"])
val = vchat[-16:]
needles = [t[:120] for t in val if len(t) > 120]
hits = set()
with open("data/poolBIG/pool.jsonl", encoding="utf-8") as f:
    for line in f:
        for i, n in enumerate(needles):
            if n in line:
                hits.add(i)
print("val rows:", len(val), "| non-trivial needles:", len(needles))
print("val rows whose first 120 chars appear in poolBIG:", len(hits))
for i in sorted(hits)[:5]:
    print("  hit:", needles[i][:80])
