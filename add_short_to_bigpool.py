"""add_short_to_bigpool.py - append the 1,555 short direct-answer rows to data/poolBIG.

Why: the v5 model (roll-SHORTBASE-FIX-100M) is the first checkpoint that stops by itself
(stop 5/5, loops 0/5) because its pool contained 1,555 short direct answers ("<user> hi
<assistant> Hello there!<eos>"). The big pool (156M tok) has none, so without them the
big run could un-learn short answers. train_pool.py draws from src=="short-direct" with
probability POOL_SHORT_P on chat steps, so they need to be in the pool file.

Reads: data/pool10M_shortbase/pool.jsonl rows with src == "short-direct".
Writes: appends them to data/poolBIG/pool.jsonl (idempotent: skips if already present)
        and updates data/poolBIG/meta.json.
"""
import json
import os

BIG = "data/poolBIG/pool.jsonl"
SRC = "data/pool10M_shortbase/pool.jsonl"

short = []
for line in open(SRC, encoding="utf-8"):
    o = json.loads(line)
    if o.get("src") == "short-direct":
        short.append(o)

# check if already appended
already = 0
with open(BIG, encoding="utf-8") as f:
    for i, line in enumerate(f):
        if '"short-direct"' in line:
            already += 1
if already >= len(short):
    print("already present: %d short-direct rows -> nothing to do" % already)
else:
    with open(BIG, "a", encoding="utf-8") as w:
        for o in short:
            w.write(json.dumps(o) + "\n")
    print("appended %d short-direct rows to %s" % (len(short), BIG))

meta = json.load(open("data/poolBIG/meta.json"))
meta["counts"]["short-direct"] = len(short)
meta["tokens"]["short-direct"] = sum(o["ntok"] for o in short)
meta["total_tokens"] = sum(meta["tokens"].values())
meta["licences"]["short-direct"] = "MIT (own hand-written + csqa etc. - build_shortbase_pool.py)"
json.dump(meta, open("data/poolBIG/meta.json", "w"), indent=1)
print("meta updated: total_tokens %.1fM (+ short-direct %.1fM)"
      % (meta["total_tokens"] / 1e6, meta["tokens"]["short-direct"] / 1e6))
