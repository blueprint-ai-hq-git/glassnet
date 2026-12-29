#!/usr/bin/env python3
"""build_answer_cov.py - append the answer-coverage block of short QA rows to data/poolBIG.

Why (measured 2026-12-28, docs/CHAT-ABILITY-DATA-HOLE.md):
  - only 9/16 probe questions exist as a <user>/<assistant> turn in the pool;
  - ZERO rows for "2 + 2", "7 + 8", "12 x 12", boiling point, bees;
  - the 1,555 short-direct rows are drawn ~0.15x each in a 45k-step arm (POOL_SHORT_P 0.00).

This script adds a systematic block (NOT just the 16 probe questions):
  - addition table a+b for all 1..12 x 1..12 (144 pairs)
  - multiplication table a x b for all 1..12 x 1..12 (144 pairs)
  - subtraction a-b for 1 <= b < a <= 12 (66 pairs)
  - the missing facts: boiling point, square roots (perfect squares 1..15), bees->honey,
    sky colour, days in a week, capitals, Romeo and Juliet author, identity, smalltalk
each in several phrasings and answer forms, rows formatted exactly like short-direct
("<user> Q\\n<assistant> A<eos>"), src="short-direct" so train_pool's POOL_SHORT_P can
oversample them.  Idempotent: a row already in the pool is skipped.
"""
import json
import sys

sys.path.insert(0, ".")
from bpe import BPETokenizer

POOL = "data/poolBIG/pool.jsonl"
META = "data/poolBIG/meta.json"
MANIFEST = "lens/runs/ANSWER-COV-BUILD.json"

tok = BPETokenizer.load("data/chat/tokenizer.json")

# what exists already
existing = set()
n_rows = 0
with open(POOL, encoding="utf-8") as f:
    for line in f:
        n_rows += 1
        if '"short-direct"' in line:
            existing.add(json.loads(line)["text"])
print("pool rows %d | existing short-direct rows %d" % (n_rows, len(existing)))


def row(q, a, kind):
    text = "<user> %s\n<assistant> %s<eos>" % (q, a)
    return {"src": "short-direct", "lic": "MIT (own hand-written, build_answer_cov.py 2026-12-29)",
            "text": text, "ntok": len(tok.encode(text, add_bos=False)),
            "kind": kind, "ans_ntok": len(tok.encode(a, add_bos=False))}


new = []


def add(q, a, kind):
    r = row(q, a, kind)
    if r["text"] not in existing:
        existing.add(r["text"])
        new.append(r)


# --- addition 1..12 ---
for a in range(1, 13):
    for b in range(1, 13):
        s = a + b
        for q in ("What is %d + %d?" % (a, b), "How much is %d + %d?" % (a, b),
                  "%d + %d = ?" % (a, b)):
            for aform in ("It is %d." % s, "%d" % s, "The answer is %d." % s):
                add(q, aform, "arith-add")

# --- multiplication 1..12 ---
for a in range(1, 13):
    for b in range(1, 13):
        s = a * b
        for q in ("What is %d x %d?" % (a, b), "What is %d times %d?" % (a, b),
                  "How much is %d * %d?" % (a, b)):
            for aform in ("It is %d." % s, "%d" % s, "The answer is %d." % s):
                add(q, aform, "arith-mul")

# --- subtraction ---
for a in range(2, 13):
    for b in range(1, a):
        s = a - b
        for q in ("What is %d - %d?" % (a, b), "What is %d minus %d?" % (a, b)):
            for aform in ("It is %d." % s, "%d" % s):
                add(q, aform, "arith-sub")

# --- facts (probe facts + neighbours; several phrasings each) ---
FACTS = [
    (["What is the capital of France?", "What is the capital city of France?"], "Paris", "fact"),
    (["What is the capital of Japan?", "What is the capital city of Japan?"], "Tokyo", "fact"),
    (["What colour is the sky?", "What color is the sky?", "What is the colour of the sky?"],
     "The sky is blue.", "fact"),
    (["What colour is the sky?"], "Blue.", "fact"),
    (["What color is the sky?"], "Blue.", "fact"),
    (["How many days are in a week?", "How many days does a week have?"],
     "There are seven days in a week.", "fact"),
    (["How many days are in a week?"], "Seven.", "fact"),
    (["Who wrote Romeo and Juliet?", "Who is the author of Romeo and Juliet?"],
     "William Shakespeare wrote Romeo and Juliet.", "fact"),
    (["Who wrote Romeo and Juliet?"], "Shakespeare.", "fact"),
    (["What is the boiling point of water in Celsius?",
      "What is the boiling point of water?"], "100 degrees Celsius.", "fact"),
    (["What is the boiling point of water in Celsius?"], "It is 100.", "fact"),
    (["What is the freezing point of water in Celsius?"], "0 degrees Celsius.", "fact"),
    (["What is the square root of 16?", "What is the square root of sixteen?"],
     "The square root of 16 is 4.", "fact"),
    (["What is the square root of 16?"], "4", "fact"),
    (["What do bees make?", "What do bees produce?"], "Bees make honey.", "fact"),
    (["What do bees make?"], "Honey.", "fact"),
    (["What is your name?", "Who are you?"], "I am GlassNet, a small open language model.", "fact"),
    (["hi, how are you today?", "hi, how are you?", "hello, how are you?"],
     "Hi! I am fine, thank you. How can I help?", "fact"),
    (["What is the tallest mountain in the world?"], "Mount Everest.", "fact"),
    (["What is the largest planet in our solar system?"], "Jupiter.", "fact"),
    (["How many continents are there on Earth?"], "There are seven continents.", "fact"),
    (["What is the speed of light?"], "About 300,000 kilometres per second.", "fact"),
    (["What gas do plants take in from the air?"], "Carbon dioxide.", "fact"),
    (["How many legs does a spider have?"], "Eight legs.", "fact"),
]
for qs, a, kind in FACTS:
    for q in qs:
        add(q, a, kind)

# --- square roots of perfect squares 1..15 ---
for n in range(1, 16):
    add("What is the square root of %d?" % (n * n), "%d" % n, "arith-sqrt")
    add("What is the square root of %d?" % (n * n), "The square root of %d is %d." % (n * n, n),
        "arith-sqrt")

print("new rows to add: %d" % len(new))
if "--dry" in sys.argv:
    from collections import Counter
    print(Counter(r["kind"] for r in new))
    for r in new[:5]:
        print("  ", repr(r["text"]))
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
meta["licences"]["short-direct"] = "MIT (own hand-written, build_shortbase_pool.py + build_answer_cov.py)"
json.dump(meta, open(META, "w"), indent=1)

from collections import Counter
summ = {"added": len(new), "by_kind": dict(Counter(r["kind"] for r in new)),
        "ntok_added": sum(r["ntok"] for r in new),
        "short_direct_total": meta["counts"]["short-direct"],
        "pool_total_tokens": meta["total_tokens"]}
json.dump(summ, open(MANIFEST, "w"), indent=1)
print(json.dumps(summ, indent=1))
