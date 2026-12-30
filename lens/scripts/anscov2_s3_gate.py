#!/usr/bin/env python3
"""anscov2_s3_gate.py - binary verdict for the SEED-3 replication of the WIDE (1..20) arm (roll-ANSCOV2-S3-100M).

Pre-registered gate (lens/runs/ANSCOV2-S3-PREDICTIONS.txt, written before the run):
  A) speech: stop_by_eos >= 4/5 AND loops <= 1/5             (lens/runs/anscov2_s3_gate.txt)
  B) probe exact >= 5 of the 11 checkable questions          (lens/runs/anscov2_s3_probe.txt)
  C) INTERPOLATION arithmetic (withheld pairs inside 1..20, never trained) exact >= 2/10
                                                             (lens/runs/ANSCOV2-S3-ARITH.json -> interp)
  D) NOT a clause, reported: extrapolation (numbers 21..30) and in-table 13..20 counts.
PASS only if A, B and C all hold; a failed clause is recorded FAILED, no redefinition.
"""
import json
import os
import re

ROOT = "/run/media/yahya/HARD DISK 4/GlassNet"
os.chdir(ROOT)

SPEECH = "lens/runs/anscov2_s3_gate.txt"
PROBE = "lens/runs/anscov2_s3_probe.txt"
ARITH = "lens/runs/ANSCOV2-S3-ARITH.json"
OUT = "lens/runs/ANSCOV2-S3-GATE.json"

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
    if not os.path.exists(path):
        return None
    txt = open(path, "r", errors="replace").read()
    m = None
    for m in SPEECH_RE.finditer(txt):
        pass
    if not m:
        return None
    return {"stop_by_eos": int(m.group(1)), "questions": int(m.group(2)),
            "loops": int(m.group(3)), "loops_den": int(m.group(4))}


def parse_probe(path):
    if not os.path.exists(path):
        return None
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
    return {"n_questions": len(ans), "exact_count": len(exact), "exact": exact, "answers": ans}


sp = parse_speech(SPEECH)
pr = parse_probe(PROBE)
ar = json.load(open(ARITH)) if os.path.exists(ARITH) else None
if not (sp and pr and ar):
    print("INCOMPLETE: inputs missing (speech=%s probe=%s arith=%s)" % (bool(sp), bool(pr), bool(ar)))
    raise SystemExit(2)

clauses = {
    "A_speech": bool(sp["stop_by_eos"] >= 4 and sp["loops"] <= 1),
    "B_probe_exact": bool(pr["exact_count"] >= 5),
    "C_interp_arith": bool(ar["groups"]["interp"]["exact"] >= 2),
}
verdict = "PASS" if all(clauses.values()) else "FAIL"
out = {"arm": "ANSCOV2-S3K2048 (roll-ANSCOV2-S3-100M)", "verdict": verdict, "clauses": clauses,
       "speech": sp, "probe": pr, "arith": ar}
json.dump(out, open(OUT, "w"), indent=1)

print("WIDE ANSWER-COVERAGE ARM GATE - SEED 3 (numbers 1..20, interpolation split)")
print("  A speech        :", sp, "->", clauses["A_speech"])
print("  B probe exact   : %s/11 checkable (of %s Qs) -> %s"
      % (pr["exact_count"], pr["n_questions"], clauses["B_probe_exact"]))
print("     exact        :", pr["exact"])
print("  C INTERP arith  : %d/%d -> %s (D: table20 %d/%d, extrap %d/%d - not clauses)"
      % (ar["groups"]["interp"]["exact"], ar["groups"]["interp"]["n"], clauses["C_interp_arith"],
         ar["groups"]["table20"]["exact"], ar["groups"]["table20"]["n"],
         ar["groups"]["extrap"]["exact"], ar["groups"]["extrap"]["n"]))
print("VERDICT:", verdict)
print("OUTCOME: ANSCOV2_S3_%s" % verdict)
