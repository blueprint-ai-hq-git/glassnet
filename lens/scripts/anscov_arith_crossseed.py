#!/usr/bin/env python3
"""Read-only cross-seed comparison of the WIDE (1..20) answer-coverage arm over
the FULL arithmetic probe, all three question groups (table20, interp, extrap).

Source = raw probe_arith2.py text dumps:
  lens/runs/anscov2_arith.txt     (seed 1)
  lens/runs/anscov2_s2_arith.txt  (seed 2)
  lens/runs/anscov2_s3_arith.txt  (seed 3, included automatically once axis 1 wrote it)
Each '== <group>: exact X/Y' summary trailer names the rows buffered before it
(same convention as anscov_interp_failuremodes.py). The printed 'got' number is
taken from the row itself and re-checked against the trailer count.

Writes lens/runs/ANSCOV2-ARITH-CROSSSEED.json. Reads nothing else, changes nothing.
"""
import json
import os
import re
import sys

ROWS = re.compile(r"What is (.+?)\s+want\s+(\d+)\s+got\s+(\d+)\s*(OK)?")
HDR = re.compile(r"==\s*(\S+):\s*exact\s*(\d+)/(\d+)")

FILES = [
    ("seed1", "lens/runs/anscov2_arith.txt"),
    ("seed2", "lens/runs/anscov2_s2_arith.txt"),
    ("seed3", "lens/runs/anscov2_s3_arith.txt"),
]
GROUPS = ["table20", "interp", "extrap"]


def parse(path):
    out, pending = {}, []
    for line in open(path):
        m = ROWS.search(line)
        if m:
            pending.append(dict(q="What is " + m.group(1).strip(), want=int(m.group(2)),
                                got=int(m.group(3)), ok=bool(m.group(4))))
            continue
        h = HDR.search(line)
        if h:
            out[h.group(1)] = dict(printed=(int(h.group(2)), int(h.group(3))), rows=pending)
            pending = []
    return out


def main():
    arms = {}
    for name, path in FILES:
        if os.path.exists(path):
            arms[name] = parse(path)
        else:
            print(f"NOT YET: {path}")

    checks = {}
    for arm, groups in arms.items():
        for g in GROUPS:
            if g in groups:
                rows = groups[g]["rows"]
                checks[f"{arm}/{g}"] = dict(
                    rows=len(rows), ok=sum(1 for r in rows if r["ok"]),
                    printed=groups[g]["printed"])

    # per-group, per-question answer matrix
    table = {}
    for arm, groups in arms.items():
        for g in GROUPS:
            for r in groups.get(g, {}).get("rows", []):
                key = f"{g} | {r['q']}"
                table.setdefault(key, {"group": g, "want": r["want"]})[arm] = r["got"]

    names = sorted(arms)
    agree = {}
    for g in GROUPS:
        gq = [k for k, v in table.items() if v["group"] == g]
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                shared = [k for k in gq if table[k].get(a) is not None and table[k].get(b) is not None]
                if not shared:
                    continue
                agree[f"{g}:{a}~{b}"] = dict(
                    shared=len(shared),
                    same_answer=sum(1 for k in shared if table[k][a] == table[k][b]),
                    both_correct=sum(1 for k in shared
                                     if table[k][a] == table[k][b] == table[k]["want"]))

    # how often each arm's answer is the same wrong number (collapse signature)
    collapse = {}
    for arm in names:
        for g in GROUPS:
            gots = [r["got"] for r in arms[arm].get(g, {}).get("rows", [])]
            wrong = [r["got"] for r in arms[arm].get(g, {}).get("rows", []) if not r["ok"]]
            if wrong:
                mode = max(set(wrong), key=wrong.count)
                collapse[f"{arm}/{g}"] = dict(wrong=len(wrong), mode_answer=mode,
                                              mode_count=wrong.count(mode),
                                              distinct_got=len(set(gots)))

    out = dict(checks=checks, table=table, agreement=agree, collapse=collapse,
               arms=list(names))
    with open("lens/runs/ANSCOV2-ARITH-CROSSSEED.json", "w") as f:
        json.dump(out, f, indent=1)

    print("arm/group            rows  ok  printed")
    for k, v in checks.items():
        flag = "" if v["ok"] == v["printed"][0] and v["rows"] == v["printed"][1] else "  MISMATCH"
        print(f"{k:20s} {v['rows']:4d} {v['ok']:3d}  {v['printed'][0]}/{v['printed'][1]}{flag}")
    print()
    print("wrong-answer collapse (does the arm keep saying the same wrong number?)")
    for k, v in collapse.items():
        print(f"{k:20s} wrong={v['wrong']:2d} mode={v['mode_answer']} x{v['mode_count']} "
              f"distinct_got={v['distinct_got']}")
    print()
    print("cross-seed agreement over the shared questions")
    for k, v in agree.items():
        print(f"{k:28s} shared={v['shared']:2d} same_answer={v['same_answer']:2d} "
              f"both_correct={v['both_correct']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
