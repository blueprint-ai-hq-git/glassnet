#!/usr/bin/env python3
"""build_pool_interp_control.py - 2026-12-30: LEARNABILITY CONTROL for the withheld interpolation pairs.

The WIDE (1..20) answer-coverage arm failed its interpolation clause 0/10 on all three seeds
(lens/runs/ANSCOV2-3SEED-SUMMARY.txt). That failure has two possible readings:
  (a) the model has the capacity to store those pairs and simply never saw them (coverage/generalisation gap)
  (b) the model cannot acquire them even when trained on them (capacity failure)
This build makes a SMALL pool from data/poolBIG/pool.jsonl that is identical to the wide arm's
short-direct rows PLUS the 48 withheld pairs (the same two phrasings and two answer forms that
build_answer_cov2.py uses for every other pair) PLUS a 30,000-row replay slice of the general pool
so the model does not collapse to drills. The withheld rows are added WITHOUT touching data/poolBIG.

Read-only on poolBIG; writes a new directory data/poolINTERPCTRL/ (nothing overwritten).
Output: data/poolINTERPCTRL/pool.jsonl, data/poolINTERPCTRL/meta.json
"""
import json
import os
import sys

sys.path.insert(0, ".")
from bpe import BPETokenizer

POOL = "data/poolBIG/pool.jsonl"
OUT_DIR = "data/poolINTERPCTRL"
OUT = os.path.join(OUT_DIR, "pool.jsonl")
HELD_PATH = "lens/runs/ANSWER-COV2-HELDOUT.json"
REPLAY_N = 30000

tok = BPETokenizer.load("data/chat/tokenizer.json")
held = json.load(open(HELD_PATH))

os.makedirs(OUT_DIR, exist_ok=True)

short_rows = []
replay = []
n_total = 0
with open(POOL, encoding="utf-8") as f:
    for line in f:
        n_total += 1
        o = json.loads(line)
        if o.get("src") == "short-direct":
            short_rows.append(line)
        elif n_total % 10 == 0 and len(replay) < REPLAY_N:
            # 2026-12-30: every 10th non-short-direct row (a slice of the whole big pool ->
            # chat + math + code + book tracks, not the first N rows which are slimorca-only)
            replay.append(line)

# the withheld pairs are ALREADY absent from poolBIG's short-direct rows (that is the point).
# Build the drill rows with the same generator shape as build_answer_cov2.py.
existing = set()
for ln in short_rows:
    existing.add(json.loads(ln)["text"])

new = []


def add(q, a, kind):
    text = "<user> %s\n<assistant> %s" % (q, a)
    if text in existing:
        return False
    existing.add(text)
    new.append(json.dumps({"src": "short-direct",
                           "lic": "MIT (own hand-written, build_pool_interp_control.py 2026-12-30)",
                           "text": text, "ntok": len(tok.encode(text, add_bos=False)),
                           "kind": kind, "ans_ntok": len(tok.encode(a, add_bos=False))}))
    return True


n_added = 0
for a, b, s in held["add"]:
    for q in ("What is %d + %d?" % (a, b), "How much is %d + %d?" % (a, b)):
        for aform in ("It is %d.<eos>" % s, "%d<eos>" % s):
            n_added += int(add(q, aform, "arith-add2"))
for a, b, s in held["mul"]:
    for q in ("What is %d x %d?" % (a, b), "What is %d times %d?" % (a, b)):
        for aform in ("It is %d.<eos>" % s, "%d<eos>" % s):
            n_added += int(add(q, aform, "arith-mul2"))

with open(OUT, "w", encoding="utf-8") as f:
    for ln in short_rows:
        f.write(ln if ln.endswith("\n") else ln + "\n")
    for ln in new:
        f.write(ln + "\n")
    for ln in replay:
        f.write(ln if ln.endswith("\n") else ln + "\n")

meta = {"built": "2026-12-30 build_pool_interp_control.py",
        "poolBIG_lines": n_total, "short_direct_from_poolBIG": len(short_rows),
        "withheld_rows_added": n_added, "replay_rows": len(replay),
        "total_rows": len(short_rows) + n_added + len(replay),
        "held_pairs": {"add": len(held["add"]), "mul": len(held["mul"])}}
json.dump(meta, open(os.path.join(OUT_DIR, "meta.json"), "w"), indent=1)
print(json.dumps(meta))
