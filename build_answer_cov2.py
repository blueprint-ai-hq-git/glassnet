#!/usr/bin/env python3
"""build_answer_cov2.py - wider arithmetic coverage (numbers 1..20) with a clean INTERPOLATION split.

Why (measured 2026-12-29): with the 1..12 table (+2,875 rows) the combined arm answered the table
(11/14) but the unseen range 13..20 was 3/10 on seed 1, 0/10 on seed 2 - it recites table numbers.
This block widens the training table to 1..20 (400 + 400 pairs) AND withholds ~10% of the pairs
that involve a number 13..20, so the next arm can be tested on pairs INSIDE the trained range
that it never saw (interpolation) instead of only on a never-seen range (extrapolation).

Withheld rule (fixed here, saved to lens/runs/ANSWER-COV2-HELDOUT.json):
    max(a, b) >= 13 and ((a * 7 + b * 13) % 10 == 0)
Every pair inside 1..12 was already added yesterday, so only pairs touching 13..20 are withheld
(no contamination with the old table).
Idempotent: a row whose text is already in poolBIG is skipped.
"""
import json
import sys

sys.path.insert(0, ".")
from bpe import BPETokenizer

POOL = "data/poolBIG/pool.jsonl"
META = "data/poolBIG/meta.json"
HELD_OUT = "lens/runs/ANSWER-COV2-HELDOUT.json"
MANIFEST = "lens/runs/ANSWER-COV2-BUILD.json"

tok = BPETokenizer.load("data/chat/tokenizer.json")

existing = set()
n_rows = 0
with open(POOL, encoding="utf-8") as f:
    for line in f:
        n_rows += 1
        if '"short-direct"' in line:
            existing.add(json.loads(line)["text"])
print("pool rows %d | existing short-direct rows %d" % (n_rows, len(existing)))

HELD = lambda a, b: (max(a, b) >= 13) and ((a * 7 + b * 13) % 10 == 0)

new = []


def add(q, a, kind):
    text = "<user> %s\n<assistant> %s<eos>" % (q, a)
    if text in existing:
        return False
    existing.add(text)
    new.append({"src": "short-direct",
                "lic": "MIT (own hand-written, build_answer_cov2.py 2026-12-30)",
                "text": text, "ntok": len(tok.encode(text, add_bos=False)),
                "kind": kind, "ans_ntok": len(tok.encode(a, add_bos=False))})
    return True


add_held, mul_held = [], []
n_add = n_mul = 0
# --- addition 1..20, withholding HELD pairs ---
for a in range(1, 21):
    for b in range(1, 21):
        s = a + b
        if HELD(a, b):
            add_held.append([a, b, s])
            continue
        row_ok = False
        for q in ("What is %d + %d?" % (a, b), "How much is %d + %d?" % (a, b)):
            for aform in ("It is %d." % s, "%d" % s):
                if add(q, aform, "arith-add2"):
                    row_ok = True
        n_add += row_ok
# --- multiplication 1..20, withholding HELD pairs ---
for a in range(1, 21):
    for b in range(1, 21):
        s = a * b
        if HELD(a, b):
            mul_held.append([a, b, s])
            continue
        row_ok = False
        for q in ("What is %d x %d?" % (a, b), "What is %d times %d?" % (a, b)):
            for aform in ("It is %d." % s, "%d" % s):
                if add(q, aform, "arith-mul2"):
                    row_ok = True
        n_mul += row_ok

# --- the withheld pairs (never trained: the interpolation test) ---
json.dump({"rule": "max(a,b) >= 13 and (a*7 + b*13) % 10 == 0",
           "add": add_held, "mul": mul_held}, open(HELD_OUT, "w"), indent=1)

print("new rows %d (add pairs %d, mul pairs %d) | withheld: add %d pairs, mul %d pairs"
      % (len(new), n_add, n_mul, len(add_held), len(mul_held)))
if "--dry" in sys.argv:
    print("held add sample:", add_held[:6])
    print("held mul sample:", mul_held[:6])
    sys.exit(0)

if new:
    with open(POOL, "a", encoding="utf-8") as w:
        for r in new:
            w.write(json.dumps(r) + "\n")
    print("appended %d rows to %s" % (len(new), POOL))

meta = json.load(open(META))
meta["counts"]["short-direct"] = meta["counts"].get("short-direct", 0) + len(new)
meta["tokens"]["short-direct"] = meta["tokens"].get("short-direct", 0) + sum(r["ntok"] for r in new)
meta["total_tokens"] = sum(meta["tokens"].values())
json.dump(meta, open(META, "w"), indent=1)
from collections import Counter
summ = {"added": len(new), "by_kind": dict(Counter(r["kind"] for r in new)),
        "ntok_added": sum(r["ntok"] for r in new),
        "held_add": len(add_held), "held_mul": len(mul_held),
        "short_direct_total": meta["counts"]["short-direct"],
        "pool_total_tokens": meta["total_tokens"]}
json.dump(summ, open(MANIFEST, "w"), indent=1)
print(json.dumps(summ, indent=1))
