#!/usr/bin/env python3
"""anscov2_s1_final_compare.py - best.pt (step 5249) vs final.pt (step 18000) of wide seed 1.

Scores the SAME three gate inputs (speech, 48-Q probe, arith json) for both checkpoints
with the exact same parsers the gate uses (copied from anscov2_gate.py). Read-only;
prints side by side and the delta. Not a gate redefinition: the gate stays on best.pt.
"""
import json
import os
import re

ROOT = "/run/media/yahya/HARD DISK 4/GlassNet"
os.chdir(ROOT)

FACTS = [
    ("What is 2 + 2?", [r"\b4\b", r"\bfour\b"]),
    ("What is 7 + 8?", [r"\b15\b", r"\bfifteen\b"]),
    ("What is 12 x 12?", [r"\b144\b", r"one hundred (and )?forty[- ]four"]),
    ("What is the capital of France?", [r"\bparis\b"]),
    ("What is the capital of Japan?", [r"\btokyo\b"]),
    ("What colour is the sky?", [r"\bblue\b"]),
    ("How many days are in a week?", [r"\b7\b", r"\bseven\b"]),
    ("Who wrote Romeo and Juliet?", [r"\bshakespeare\b"]),
    ("What is the boiling point of water in Celsius?", [r"\b100\b", r"\bhundred\b"]),
    ("What is the square root of 16?", [r"\b4\b", r"\bfour\b"]),
    ("What do bees make?", [r"\bhoney\b"]),
]
SPEECH_RE = re.compile(r"VERDICT: stop_by_eos (\d+)/(\d+) \| loops (\d+)/(\d+)")


def parse_speech(path):
    txt = open(path, "r", errors="replace").read()
    m = None
    for m in SPEECH_RE.finditer(txt):
        pass
    if not m:
        return None
    return {"stop_by_eos": int(m.group(1)), "questions": int(m.group(2)),
            "loops": int(m.group(3)), "loops_den": int(m.group(4))}


def parse_probe(path):
    txt = open(path, "r", errors="replace").read()
    blocks = re.split(r"^Q: ", txt, flags=re.M)[1:]
    ans = {}
    for b in blocks:
        lines = b.split("\n")
        q = lines[0].strip()
        a = ""
        for ln in lines[1:]:
            if ln.strip().startswith("A: "):
                a = ln.strip()[3:].strip()
                break
        ans[q] = a
    exact = []
    for q, pats in FACTS:
        a = None
        for k in ans:
            if k.strip().lower() == q.strip().lower() or q.strip().lower() in k.lower():
                a = ans[k]
                break
        if a is None:
            continue
        if any(re.search(p, a.lower()) for p in pats):
            exact.append(q)
    return {"n_questions": len(ans), "exact_count": len(exact), "exact": exact}


PAIRS = [
    ("best  (step 5249)", "lens/runs/anscov2_gate.txt", "lens/runs/anscov2_probe.txt",
     "lens/runs/ANSCOV2-ARITH.json"),
    ("final (step 18000)", "lens/runs/anscov2_s1final_gate.txt", "lens/runs/anscov2_s1final_probe.txt",
     "lens/runs/ANSCOV2-S1FINAL-ARITH.json"),
]
rows = []
for label, sp, pr, ar in PAIRS:
    if not (os.path.exists(sp) and os.path.exists(pr) and os.path.exists(ar)):
        print("MISSING input for", label, "-> speech %s probe %s arith %s" % (
            os.path.exists(sp), os.path.exists(pr), os.path.exists(ar)))
        raise SystemExit(2)
    s = parse_speech(sp)
    p = parse_probe(pr)
    a = json.load(open(ar))
    rows.append((label, s, p, a))

print("WIDE SEED 1 - best.pt vs final.pt (same gate parsers, read-only)")
print("checkpoint        | step  | A_stop | A_loops | B_exact | table20 | interp | extrap")
for label, s, p, a in rows:
    g = a["groups"]
    print("%-17s | %5d |   %d/%d |     %d/%d |   %2d/11 |  %2d/%d  |  %2d/%d |  %2d/%d" % (
        label, int(a.get("step", -1)), s["stop_by_eos"], s["questions"], s["loops"], s["loops_den"],
        p["exact_count"], g["table20"]["exact"], g["table20"]["n"],
        g["interp"]["exact"], g["interp"]["n"], g["extrap"]["exact"], g["extrap"]["n"]))
(_, s0, p0, a0), (_, s1, p1, a1) = rows
g0, g1 = a0["groups"], a1["groups"]
print("delta final-best  |  step | A_stop %+d  | A_loops %+d  | B %+d | table20 %+d | interp %+d | extrap %+d" % (
    s1["stop_by_eos"] - s0["stop_by_eos"], s1["loops"] - s0["loops"],
    p1["exact_count"] - p0["exact_count"],
    g1["table20"]["exact"] - g0["table20"]["exact"],
    g1["interp"]["exact"] - g0["interp"]["exact"],
    g1["extrap"]["exact"] - g0["extrap"]["exact"]))
print("best exact probe:", p0["exact"])
print("final exact probe:", p1["exact"])
