#!/usr/bin/env python3
"""check_anscov2_leak_v3.py - v3 leak scan for the 10 held-out interp pairs.

v2 (check_anscov2_leak_broad.py) only matched the symbolic forms "N + M" / "N x M".
This v3 adds the phrasings that v2 could NOT see:
  - word operators between digits:  "15 plus 5", "6 times 16", "3 and 13"
  - spelled-out numbers, digits or words either side:
        "five plus fifteen", "three times thirteen", "sixteen plus six"
  - the same in reversed order (regex covers both by matching the pair set).

drill vs prose rule is identical to v2: drill = user's arithmetic expression is
essentially the whole answer line (short text, the true answer string present).

Read-only over data/poolBIG/pool.jsonl. Writes lens/runs/ANSCOV2-LEAK-BROAD-V3.json.
No gate change, no data change.
"""
import json
import re

ROOT = "/run/media/yahya/HARD DISK 4/GlassNet"
POOL = ROOT + "/data/poolBIG/pool.jsonl"
HELD = ROOT + "/lens/runs/ANSWER-COV2-HELDOUT.json"
OUT = ROOT + "/lens/runs/ANSCOV2-LEAK-BROAD-V3.json"

held = json.load(open(HELD))
ha = sorted(tuple(int(v) for v in x) for x in held["add"])
hm = sorted(tuple(int(v) for v in x) for x in held["mul"])
interp_add = [(a, b, c) for a, b, c in ha[:5]]
interp_mul = [(a, b, c) for a, b, c in hm[:5]]

WORDS = {3: "three", 4: "four", 5: "five", 6: "six", 7: "seven",
         13: "thirteen", 14: "fourteen", 15: "fifteen", 16: "sixteen", 17: "seventeen"}
NUM = {}
for n, w in WORDS.items():
    NUM[str(n)] = n
    NUM[w] = n

want = {}
for a, b, ans in interp_add:
    want[("add", frozenset((a, b)))] = (a, b, ans)
for a, b, ans in interp_mul:
    want[("mul", frozenset((a, b)))] = (a, b, ans)

wordre = "|".join(sorted(WORDS.values(), key=len, reverse=True))
numtok = r"(\d{1,2}|%s)" % wordre
EXPR = re.compile(numtok + r"\s*(plus|added to|times|multiplied by|x|and)\s*" + numtok,
                  re.IGNORECASE)

stats = {"drill": {}, "prose": {}}
samples = {"drill": {}, "prose": {}}
n_lines = 0
with open(POOL, "r", errors="replace") as f:
    for i, line in enumerate(f, 1):
        n_lines += 1
        low = line.lower()
        # cheap gate: every hit must contain the word "plus"/"times"/"multiplied"/"and"
        if "plus" not in low and "times" not in low and "multiplied" not in low and " and " not in low:
            continue
        for m in EXPR.finditer(line):
            x = NUM.get(m.group(1).lower())
            y = NUM.get(m.group(3).lower())
            if x is None or y is None or x == y:
                continue
            op = m.group(2).lower()
            kind = "add" if op in ("plus", "added to", "and") else "mul"
            key = (kind, frozenset((x, y)))
            if key not in want:
                continue
            a, b, ans = want[key]
            label = ("%s:%dx%d" if kind == "mul" else "%s:%d+%d") % (kind, a, b)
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
                    {"line": i, "src": src, "lic": lic, "kind": kindrow,
                     "len": len(txt), "text": txt[:240]})

res = {"pool_lines": n_lines, "interp_add": interp_add, "interp_mul": interp_mul,
       "drill_counts": stats["drill"], "prose_counts": stats["prose"],
       "drill_pairs": sorted(set(stats["drill"])),
       "drill_samples": samples["drill"], "prose_samples": samples["prose"]}
json.dump(res, open(OUT, "w"), indent=1)
print("pool_lines", n_lines)
print("DRIVER DRILL counts:", json.dumps(stats["drill"]))
print("drill pairs:", sorted(set(stats["drill"])))
print("prose pairs:", sorted(set(stats["prose"])))
for k, v in samples["drill"].items():
    for s in v:
        print("  DRILL", k, s["line"], s["src"], s["lic"], repr(s["text"][:200]))
