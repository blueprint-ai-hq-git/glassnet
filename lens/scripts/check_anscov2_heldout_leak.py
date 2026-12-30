#!/usr/bin/env python3
"""check_anscov2_heldout_leak.py - read-only integrity check for the wide (1..20) arm gate clause C.

Clause C of the wide answer-coverage gate scores INTERP pairs that build_answer_cov2.py was
supposed to WITHHOLD from training. probe_arith2.py picks INTERP as the first 5 sorted pairs of
each held list in lens/runs/ANSWER-COV2-HELDOUT.json. This script:
  1. rebuilds the exact 10 INTERP questions probe_arith2.py will ask,
  2. scans data/poolBIG/pool.jsonl (the training corpus both seeds train on) for every one of
     those questions in all four templates the builder uses, plus the reversed pair order,
  3. reports counts (expected 0 everywhere if the split is clean).
No write to data; only lens/runs/ANSCOV2-S2-HELDOUT-LEAKCHECK.json.
"""
import json
import os
import sys

ROOT = "/run/media/yahya/HARD DISK 4/GlassNet"
os.chdir(ROOT)

HELD = json.load(open("lens/runs/ANSWER-COV2-HELDOUT.json"))
held_add = sorted(tuple(int(v) for v in x) for x in HELD["add"])
held_mul = sorted(tuple(int(v) for v in x) for x in HELD["mul"])

interp_add = [(a, b) for a, b, _ in held_add[:5]]
interp_mul = [(a, b) for a, b, _ in held_mul[:5]]

needles = []
for a, b in interp_add:
    for x, y in ((a, b), (b, a)):
        needles += ["What is %d + %d?" % (x, y), "How much is %d + %d?" % (x, y)]
for a, b in interp_mul:
    for x, y in ((a, b), (b, a)):
        needles += ["What is %d x %d?" % (x, y), "What is %d times %d?" % (x, y)]
needles = sorted(set(needles))
nbytes = {n: n.encode() for n in needles}
counts = {n: 0 for n in needles}
rows = 0
sample_rows = []

POOL = "data/poolBIG/pool.jsonl"
with open(POOL, "rb") as f:
    for line in f:
        rows += 1
        hit = False
        for n, nb in nbytes.items():
            if nb in line:
                counts[n] += 1
                hit = True
        if hit and len(sample_rows) < 12:
            try:
                sample_rows.append(json.loads(line)["text"][:160])
            except Exception:
                sample_rows.append(line[:160].decode("utf-8", "replace"))

total = sum(counts.values())
out = {
    "pool": POOL,
    "pool_rows": rows,
    "interp_add": interp_add,
    "interp_mul": interp_mul,
    "needles": len(needles),
    "total_hits": total,
    "counts_nonzero": {k: v for k, v in counts.items() if v},
    "sample_rows": sample_rows,
    "verdict": "CLEAN" if total == 0 else "LEAK",
}
json.dump(out, open("lens/runs/ANSCOV2-S2-HELDOUT-LEAKCHECK.json", "w"), indent=1)
print("pool rows", rows, "| needles", len(needles), "| total hits", total,
      "| verdict", out["verdict"])
for k, v in out["counts_nonzero"].items():
    print("  HIT", v, k)
for s in sample_rows:
    print("  sample:", s)
