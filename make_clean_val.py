"""make_clean_val.py - build a val file for the big-pool arm without pool contamination.

check_val_overlap.py showed 6 of the 16 held-out chat rows (last 16 chat rows of
data/pool10M/pool.jsonl) also appear in data/poolBIG/pool.jsonl -> scoring on them
would be scoring on training data. This writes data/valBIG/val.jsonl containing ONLY
the pool10M chat rows whose first 120 chars do NOT appear in poolBIG (and keeps the
original row order so the val is still the "last N chat rows" of that file).
"""
import json
import os

TRACK_OF = {"smol-magpie-ultra": "chat", "oasst2": "chat",
            "orca-math": "math", "openwebtext": "book"}
chat = []
for line in open("data/pool10M/pool.jsonl", encoding="utf-8"):
    o = json.loads(line)
    if TRACK_OF.get(o["src"]) == "chat":
        chat.append(o)
val = chat[-16:]
needles = {t["text"][:120] for t in val if len(t["text"]) > 120}
hits = set()
with open("data/poolBIG/pool.jsonl", encoding="utf-8") as f:
    for line in f:
        for n in needles:
            if n in line:
                hits.add(n)

os.makedirs("data/valBIG", exist_ok=True)
keep = [t for t in val if (t["text"][:120] not in hits)]
with open("data/valBIG/val.jsonl", "w", encoding="utf-8") as w:
    for t in keep:
        w.write(json.dumps(t) + "\n")
print("val rows total 16 -> clean kept %d (dropped %d that are in poolBIG)"
      % (len(keep), 16 - len(keep)))
print("clean val file: data/valBIG/val.jsonl")
