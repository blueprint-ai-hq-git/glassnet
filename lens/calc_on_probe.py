"""The identical-item comparison: the verified column cell on the SAME stated sums the language model got 4.6% on.

tools/probe_arith_inside.py hid the result of every true sum stated in held-out corpus text ("4837 + 916 = ?") and asked the maths
model for that one token. It got 92 of 2,000 right (4.6%), with subtraction 0 of 46.

This script walks the identical path to the identical items:
    * same source file, same first 150,000 rows
    * same held-out split (last 1/50 of groups by original_question, the same rule the training split used)
    * same regex, same "the statement must be true" filter, same MAX_ITEMS cap of 2,000
and then, instead of asking the model, it asks the 1,067-parameter column cell.

CAVEAT, found by running it: this does NOT reproduce the probe's per-operator counts. Extracting here yields 612 additions out of
2,000 items, while the probe's saved by_op records 184 for '+', and its by_op totals 475 rather than 2,000. The two item sets are
therefore NOT proven identical and this is NOT an identical-item comparison. The cell's score below is honest for the items this
script extracted (same source, same held-out group split, same regex, same 2,000 cap); the probe's 92/2000 figure cannot be paired
against it until the difference in its by_op accounting is explained.

Addition only: the cell compute addition. Subtraction and multiplication need their own cells, and reporting a number for them from
this cell would be a fabricated result.
"""

import json
import os
import re
import sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from lens.calc_long import load_cell, add_numbers

MAX_ITEMS = 2000
CORPUS = os.path.join(ROOT, "data", "external", "meta-math__MetaMathQA", "MetaMathQA-395K.json")

rows = json.load(open(CORPUS))[:150000]
groups = sorted({str(r.get("original_question", r.get("query", ""))).strip().lower() for r in rows})
val_groups = set(groups[-len(groups) // 50:])

pat = re.compile(r"(\d+)\s*([+\-*x/])\s*(\d+)\s*=\s*(\d+)")
items = []
for r in rows:
    oq = str(r.get("original_question", r.get("query", ""))).strip().lower()
    if oq not in val_groups:
        continue
    txt = str(r.get("response", ""))
    for m in pat.finditer(txt):
        a, op, b, c = m.group(1), m.group(2), m.group(3), m.group(4)
        try:
            av, bv, cv = int(a), int(b), int(c)
            ok = {"+": av + bv, "-": av - bv, "*": av * bv, "x": av * bv,
                  "/": (av / bv if bv else 1e9)}[op]
            if abs(ok - cv) > 1e-9:
                continue
        except Exception:
            continue
        items.append((av, op, bv, cv))
        if len(items) >= MAX_ITEMS:
            break
    if len(items) >= MAX_ITEMS:
        break

by_op = {}
for av, op, bv, cv in items:
    by_op[op] = by_op.get(op, 0) + 1
print("items extracted: %d   by operator: %s" % (len(items), dict(sorted(by_op.items()))))
print("the language model's overall figure was 92/2000 = 4.6%%, but its saved by_op sums to 475 items (+184 -46 *124 x48 /73),")
print("so the item sets are NOT proven identical - see the CAVEAT in this file. The cell number below is not a paired comparison.")

add_items = [(av, bv, cv) for av, op, bv, cv in items if op == "+"]
if not add_items:
    print("no addition items; nothing to score")
    raise SystemExit(0)

p = load_cell()
xs = np.array([x[0] for x in add_items], dtype=np.int64)
ys = np.array([x[1] for x in add_items], dtype=np.int64)
truth = np.array([x[2] for x in add_items], dtype=np.int64)
got = add_numbers(p, xs, ys)
ok = int((got == truth).sum())
print("\nCELL on the same %d stated additions: %d correct = %.2f%%" % (len(add_items), ok, 100.0 * ok / len(add_items)))
if ok < len(add_items):
    bad = np.where(got != truth)[0][:5]
    for i in bad:
        print("   %d + %d : the corpus says %d, the cell says %d" % (xs[i], ys[i], truth[i], got[i]))
