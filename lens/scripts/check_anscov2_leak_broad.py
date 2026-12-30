#!/usr/bin/env python3
"""check_anscov2_leak_broad.py - broader held-out leak scan for the wide (1..20) arm (v2).

v1 (loose, per-pair regexes) matched ANY pool line containing the pair with a literal "+"/"x"
- it over-counted because word problems legitimately contain sums like "17 + 7" inside long
prose. v2 uses ONE single-pass regex over the whole pool and classifies every match:

  drill  : the arithmetic expression is essentially the whole user turn (short line,
           sum/product of the pair appears as the answer) -> this would TEACH the fact.
  prose  : the expression sits inside a word problem / long line -> incidental, not a drill.

Held-out pairs are the 10 actually scored as INTERP by probe_arith2.py:
first 5 sorted add pairs + first 5 sorted mul pairs of lens/runs/ANSWER-COV2-HELDOUT.json.

Read-only. Writes lens/runs/ANSCOV2-LEAK-BROAD.json. No gate change, no data change.
"""
import json
import re

ROOT = "/run/media/yahya/HARD DISK 4/GlassNet"
POOL = ROOT + "/data/poolBIG/pool.jsonl"
HELD = ROOT + "/lens/runs/ANSWER-COV2-HELDOUT.json"
OUT = ROOT + "/lens/runs/ANSCOV2-LEAK-BROAD.json"

held = json.load(open(HELD))
ha = sorted(tuple(int(v) for v in x) for x in held["add"])
hm = sorted(tuple(int(v) for v in x) for x in held["mul"])
interp_add = [(a, b) for a, b, _ in ha[:5]]
interp_mul = [(a, b) for a, b, _ in hm[:5]]

want = {}
for a, b in interp_add:
    want[("add", frozenset((a, b)))] = (a, b, a + b)
for a, b in interp_mul:
    want[("mul", frozenset((a, b)))] = (a, b, a * b)

EXPR = re.compile(r"(?<!\d)(\d{1,2})\s*([+xX*])\s*(\d{1,2})(?!\d)")
stats = {"drill": {}, "prose": {}}
samples = {"drill": {}, "prose": {}}
n_lines = 0
with open(POOL, "r", errors="replace") as f:
    for i, line in enumerate(f, 1):
        n_lines += 1
        for m in EXPR.finditer(line):
            x, op, y = int(m.group(1)), m.group(2), int(m.group(3))
            kind = "add" if op == "+" else "mul"
            key = (kind, frozenset((x, y)))
            if key not in want:
                continue
            a, b, ans = want[key]
            label = "%s:%dx%d" % (kind, a, b) if kind == "mul" else "%s:%d+%d" % (kind, a, b)
            # drill test: the user turn is short (<= 60 chars) and the answer appears after it
            try:
                d = json.loads(line)
                txt = d.get("text", "")
                src = d.get("src", "")
                lic = d.get("lic", "")
                kindrow = d.get("kind", "")
            except Exception:
                txt, src, lic, kindrow = line, "?", "?", "?"
            short = len(txt) <= 90 and (str(ans) in txt)
            bucket = "drill" if short else "prose"
            stats[bucket][label] = stats[bucket].get(label, 0) + 1
            if len(samples[bucket].get(label, [])) < 3:
                samples[bucket].setdefault(label, []).append(
                    {"line": i, "src": src, "lic": lic, "kind": kindrow, "len": len(txt),
                     "text": txt[:260]})

res = {"pool_lines": n_lines,
       "interp_add": interp_add, "interp_mul": interp_mul,
       "drill_counts": stats["drill"], "prose_counts": stats["prose"],
       "drill_pairs": sorted(set(stats["drill"])),
       "prose_pairs": sorted(set(stats["prose"])),
       "drill_samples": samples["drill"], "prose_samples": samples["prose"]}
json.dump(res, open(OUT, "w"), indent=1)
print("pool_lines", n_lines)
print("interp_add", interp_add)
print("interp_mul", interp_mul)
print("DRIVER DRILL counts:", json.dumps(stats["drill"]))
print("drill pairs:", sorted(set(stats["drill"])))
print("prose pairs:", sorted(set(stats["prose"])))
for k, v in samples["drill"].items():
    for s in v:
        print("  DRILL", k, s["line"], s["src"], s["lic"], repr(s["text"][:200]))
