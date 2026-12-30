#!/usr/bin/env python3
"""anscov2_item_consistency.py - read-only item-level consistency of the 5 ANSCOV2
checkpoints (s1 best/final, s2 best, s3 best/final) on the probe's 11 checkable
facts and the three arithmetic groups (table20 14, interp 10, extrap 10).

Question answered: is the per-checkpoint score variation item-level (some items
always right, others flip with checkpoint/seed) or uniform?
Reads the RAW eval logs only; writes lens/runs/ANSCOV2-ITEM-CONSISTENCY.json.
"""
import json
import re

ROOT = "/run/media/yahya/HARD DISK 4/GlassNet"

ARMS = [
    ("s1_best", "lens/runs/anscov2_arith.txt", "lens/runs/anscov2_probe.txt"),
    ("s1_final", "lens/runs/anscov2_s1final_arith.txt", "lens/runs/anscov2_s1final_probe.txt"),
    ("s2_best", "lens/runs/anscov2_s2_arith.txt", "lens/runs/anscov2_s2_probe.txt"),
    ("s3_best", "lens/runs/anscov2_s3_arith.txt", "lens/runs/anscov2_s3_probe.txt"),
    ("s3_final", "lens/runs/anscov2_s3final_arith.txt", "lens/runs/anscov2_s3final_probe.txt"),
]

FACTS = [
    ("2+2", r"What is 2 \+ 2\?", [r"\b4\b", r"\bfour\b"]),
    ("7+8", r"What is 7 \+ 8\?", [r"\b15\b", r"\bfifteen\b"]),
    ("12x12", r"What is 12 x 12\?", [r"\b144\b", r"one hundred (and )?forty[- ]four"]),
    ("capital France", r"What is the capital of France\?", [r"\bparis\b"]),
    ("capital Japan", r"What is the capital of Japan\?", [r"\btokyo\b"]),
    ("sky colour", r"What colour is the sky\?", [r"\bblue\b"]),
    ("days/week", r"How many days are in a week\?", [r"\b7\b", r"\bseven\b"]),
    ("Romeo author", r"Who wrote Romeo and Juliet\?", [r"\bshakespeare\b"]),
    ("boiling C", r"What is the boiling point of water in Celsius\?", [r"\b100\b", r"\bhundred\b"]),
    ("sqrt16", r"What is the square root of 16\?", [r"\b4\b", r"\bfour\b"]),
    ("bees", r"What do bees make\?", [r"\bhoney\b"]),
]

ROWS = re.compile(r"What is (.+?)\s+want\s+(\d+)\s+got\s+(\d+)\s*(OK)?")
HDR = re.compile(r"==\s*(\S+):\s*exact\s*(\d+)/(\d+)")
GROUPS = ["table20", "interp", "extrap"]


def parse_arith(path):
    out, pending = {}, []
    for line in open(path, errors="replace"):
        m = ROWS.search(line)
        if m:
            pending.append(dict(q=m.group(1).strip(), want=int(m.group(2)),
                                got=int(m.group(3)), ok=bool(m.group(4))))
            continue
        h = HDR.search(line)
        if h and h.group(1) in GROUPS:
            out[h.group(1)] = pending
            pending = []
    return out


def parse_probe(path):
    txt = open(path, errors="replace").read()
    blocks = re.split(r"^Q: ", txt, flags=re.M)[1:]
    ans = {}
    for b in blocks:
        lines = b.split("\n")
        q = lines[0].strip()
        for ln in lines[1:]:
            if ln.strip().startswith("A: "):
                ans[q] = ln.strip()[3:].strip()
                break
    res = {}
    for label, qpat, pats in FACTS:
        hit = None
        for k in ans:
            if re.fullmatch(qpat, k.strip(), flags=re.I):
                hit = ans[k]
                break
        res[label] = bool(hit is not None and any(re.search(p, hit.lower()) for p in pats))
    return res, ans


def main():
    arith = {a: parse_arith(p) for a, p, _ in ARMS}
    probe, _ = {}, {}
    for a, _, pp in ARMS:
        probe[a], _ = parse_probe(pp)
    names = [a for a, _, _ in ARMS]

    # probe matrix
    probe_mat = {lab: {a: int(probe[a][lab]) for a in names} for lab, _, _ in FACTS}
    # arith matrix
    arith_mat = {}
    for g in GROUPS:
        qs = []
        for a in names:
            for r in arith[a][g]:
                key = "%d %s %d" % (r["want"], "x" if " x " in " What is " + r["q"] + " " else "+", 0)
                if r["q"] not in qs:
                    qs.append(r["q"])
        for q in qs:
            row = {}
            want = None
            for a in names:
                hit = [r for r in arith[a][g] if r["q"] == q]
                if not hit:
                    row[a] = None
                    continue
                want = hit[0]["want"]
                row[a] = int(hit[0]["ok"])
            arith_mat["%s: %s" % (g, q)] = dict(group=g, q=q, want=want, **row)

    def summarize(mat, keys):
        s = {"n_items": len(keys), "by_count": {}, "always_correct": [], "never_correct": [],
             "flippers": []}
        for k in keys:
            r = mat[k]
            vec = [r[a] for a in names]
            c = sum(v for v in vec if v)
            s["by_count"][str(c)] = s["by_count"].get(str(c), 0) + 1
            if all(v == 1 for v in vec):
                s["always_correct"].append(k)
            elif all(v == 0 for v in vec):
                s["never_correct"].append(k)
            else:
                s["flippers"].append({"item": k, "correct_in": c,
                                      "vec": {a: r[a] for a in names}})
        return s

    def best_final_diff(mat, keys):
        d = {}
        for a, b in (("s1_best", "s1_final"), ("s3_best", "s3_final")):
            flipped = [k for k in keys if mat[k][a] != mat[k][b]]
            d["%s->%s" % (a, b)] = {
                "n_items": len(keys), "n_flipped": len(flipped),
                "gained": len([k for k in flipped if mat[k][b]]),
                "lost": len([k for k in flipped if mat[k][a]]),
                "flipped_items": flipped,
            }
        return d

    out = {
        "arms": names,
        "probe": {
            "summary": summarize(probe_mat, [l for l, _, _ in FACTS]),
            "matrix": probe_mat,
            "best_final_diff": best_final_diff(probe_mat, [l for l, _, _ in FACTS]),
        },
        "arith": {},
    }
    for g in GROUPS:
        keys = [k for k in arith_mat if arith_mat[k]["group"] == g]
        out["arith"][g] = {
            "summary": summarize(arith_mat, keys),
            "matrix": {k: arith_mat[k] for k in keys},
            "best_final_diff": best_final_diff(arith_mat, keys),
        }

    with open(ROOT + "/lens/runs/ANSCOV2-ITEM-CONSISTENCY.json", "w") as f:
        json.dump(out, f, indent=1)

    def show(title, mat, keys):
        print("== %s (%d items) ==" % (title, len(keys)))
        for k in keys:
            r = mat[k]
            vec = "".join(str(r[a]) for a in names)
            print("  %-34s %s  correct_in=%d" % (k, vec, sum(int(r[a]) for a in names)))
        s = summarize(mat, keys)
        print("  always_correct=%d never_correct=%d flippers=%d" % (
            len(s["always_correct"]), len(s["never_correct"]), len(s["flippers"])))
        print()

    print("arms order:", " ".join(names))
    show("probe", probe_mat, [l for l, _, _ in FACTS])
    for g in GROUPS:
        keys = sorted([k for k in arith_mat if arith_mat[k]["group"] == g],
                      key=lambda k: ((" x " not in " What is " + arith_mat[k]["q"] + " "), k))
        show(g, arith_mat, keys)

    # arith group totals per arm (sanity)
    for a in names:
        tot = {g: sum(int(r["ok"]) for r in arith[a][g]) for g in GROUPS}
        print(a, "totals", tot)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
