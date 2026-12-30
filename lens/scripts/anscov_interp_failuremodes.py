#!/usr/bin/env python3
"""Read-only failure-mode comparison of the arithmetic 'interp' group across
finished arms.

probe_arith2.py prints the '== <group>: exact X/Y' summary AFTER each block,
so rows are buffered and flushed into the group named by the FOLLOWING
summary trailer (same convention as verify_anscov2_gate_independent.py).

Writes lens/runs/ANSCOV-INTERP-FAILUREMODES.json and prints a table.
"""
import json
import re
import sys

ROWS = re.compile(r"What is (.+?)\s+want\s+(\d+)\s+got\s+(\d+)\s*(OK)?")
HDR = re.compile(r"==\s*(\S+):\s*exact\s*(\d+)/(\d+)")

FILES = [
    ("k2048_s1", "lens/runs/anscovk2048_arith.txt"),
    ("k2048_s2", "lens/runs/anscovk2048_s2_arith.txt"),
    ("k2048_s3", "lens/runs/anscovk2048_s3_arith.txt"),
    ("anscov2_s1", "lens/runs/anscov2_arith.txt"),
    ("anscov2_s2", "lens/runs/anscov2_s2_arith.txt"),
    ("anscov2_s3", "lens/runs/anscov2_s3_arith.txt"),
    ("anscov2_s1final", "lens/runs/anscov2_s1final_arith.txt"),
    ("anscov2_s3final", "lens/runs/anscov2_s3final_arith.txt"),
]


def parse(path):
    out = {}
    pending = []
    for line in open(path):
        m = ROWS.search(line)
        if m:
            pending.append(
                dict(q=m.group(1).strip(), want=int(m.group(2)), got=int(m.group(3)),
                     ok=bool(m.group(4)))
            )
            continue
        h = HDR.search(line)
        if h:
            out[h.group(1)] = dict(printed=(int(h.group(2)), int(h.group(3))),
                                   rows=pending)
            pending = []
    return out


def main():
    res = {}
    for name, path in FILES:
        try:
            res[name] = parse(path)
        except FileNotFoundError:
            print(f"MISSING {path}")
    interp = {n: g["interp"]["rows"] for n, g in res.items() if "interp" in g}

    # per-question answer matrix
    qs = []
    for n in interp:
        for r in interp[n]:
            if r["q"] not in qs:
                qs.append(r["q"])
    table = {}
    for q in sorted(qs, key=lambda s: (('+' in s), s)):
        row = {}
        for n in interp:
            hit = [r for r in interp[n] if r["q"] == q]
            row[n] = hit[0]["got"] if hit else None
        want = next(r["want"] for n in interp for r in interp[n] if r["q"] == q)
        table[q] = dict(want=want, **row)

    summary = {}
    for n in sorted(interp):
        gots = [r["got"] for r in interp[n]]
        exact = sum(1 for r in interp[n] if r["ok"])
        summary[n] = dict(
            n=len(gots), exact=exact,
            distinct_got=len(set(gots)),
            mode_answer=max(set(gots), key=gots.count) if gots else None,
            mode_count=max((gots.count(x) for x in set(gots)), default=0),
            within2=sum(1 for r in interp[n] if abs(r["got"] - r["want"]) <= 2),
        )

    # agreement between arms that share a question set
    names = sorted(interp)
    agree = {}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            shared = [q for q in table if table[q][a] is not None and table[q][b] is not None]
            if not shared:
                continue
            same = sum(1 for q in shared if table[q][a] == table[q][b])
            both_ok = sum(1 for q in shared if table[q][a] == table[q][b] == table[q]["want"])
            agree[f"{a}~{b}"] = dict(shared=len(shared), same_answer=same, both_correct=both_ok)

    out = dict(summary=summary, table=table, agreement=agree)
    with open("lens/runs/ANSCOV-INTERP-FAILUREMODES.json", "w") as f:
        json.dump(out, f, indent=1)

    print("arm           n exact distinct mode(count) within2")
    for n, s in summary.items():
        print(f"{n:13s} {s['n']:2d} {s['exact']:5d} {s['distinct_got']:8d} "
              f"{str(s['mode_answer']):>6s}({s['mode_count']}) {s['within2']:7d}")
    print()
    hdr = "question".ljust(18) + "want".rjust(6) + "".join(f"{n:>12s}" for n in names)
    print(hdr)
    for q in sorted(table, key=lambda s: (('+' not in s), s)):
        r = table[q]
        print(q.ljust(18) + str(r["want"]).rjust(6)
              + "".join(f"{str(r[n]):>12s}" for n in names))
    print()
    for k, v in agree.items():
        print(f"{k:28s} shared={v['shared']} same={v['same_answer']} both_correct={v['both_correct']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
