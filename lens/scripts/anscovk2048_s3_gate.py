#!/usr/bin/env python3
"""anscovk2048_s3_gate.py - binary verdict for the SEED-3 replication (roll-ANSCOVK2048-S3-100M).

Pre-registered gate (lens/runs/ANSCOVK2048-S3-PREDICTIONS.txt, written before the run):
  A) speech: stop_by_eos >= 4/5 AND loops <= 1/5            (lens/runs/anscovk2048_s3_gate.txt)
  B) probe exact >= 5 of the 11 checkable questions         (lens/runs/anscovk2048_s3_probe.txt)
  C) held-out arithmetic (numbers 13..20, NOT in the added table) exact >= 2/10
                                                             (lens/runs/ANSCOVK2048-S3-ARITH.json)
PASS only if A, B and C all hold; failed clauses recorded FAILED, no redefinition.
Same clauses as lens/scripts/anscovk2048_s2_gate.py - only the paths/label differ.
"""
import json
import os
import re

ROOT = "/run/media/yahya/HARD DISK 4/GlassNet"
os.chdir(ROOT)

SPEECH = "lens/runs/anscovk2048_s3_gate.txt"
PROBE = "lens/runs/anscovk2048_s3_probe.txt"
ARITH = "lens/runs/ANSCOVK2048-S3-ARITH.json"
OUT = "lens/runs/ANSCOVK2048-S3-GATE.json"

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

missing = [p for p in (SPEECH, PROBE, ARITH) if not os.path.exists(p)]
if missing or sp is None or pr is None or ar is None:
    out = {"arm": "ANSCOVK2048-S3 (roll-ANSCOVK2048-S3-100M)", "verdict": "INCOMPLETE",
           "missing_files": missing,
           "missing_parses": [n for n, v in (("speech", sp), ("probe", pr), ("arith", ar)) if v is None]}
    json.dump(out, open(OUT, "w"), indent=1)
    print("k2048 + ANSWER-COVERAGE SEED-3 GATE: INCOMPLETE - inputs missing, verdict not issued")
    print("  missing files :", missing)
    print("  missing parses:", out["missing_parses"])
    raise SystemExit(2)

clauses = {
    "A_speech": bool(sp and sp["stop_by_eos"] >= 4 and sp["loops"] <= 1),
    "B_probe_exact": bool(pr and pr["exact_count"] >= 5),
    "C_heldout_arith": bool(ar and ar["groups"]["heldout"]["exact"] >= 2),
}
verdict = "PASS" if all(clauses.values()) else "FAIL"
out = {"arm": "ANSCOVK2048-S3 (roll-ANSCOVK2048-S3-100M)", "verdict": verdict, "clauses": clauses,
       "speech": sp, "probe": pr, "arith": ar}
json.dump(out, open(OUT, "w"), indent=1)

print("k2048 + ANSWER-COVERAGE SEED-3 GATE")
print("  A speech        :", sp, "->", clauses["A_speech"])
print("  B probe exact   : %s/11 checkable (%s of %s Qs) -> %s"
      % ((pr or {}).get("exact_count"), len((pr or {}).get("exact", [])),
         (pr or {}).get("n_questions"), clauses["B_probe_exact"]))
if pr:
    print("     exact list  :", pr["exact"])
if ar:
    print("  C heldout arith : table %d/%d  heldout %d/%d -> %s"
          % (ar["groups"]["table"]["exact"], ar["groups"]["table"]["n"],
             ar["groups"]["heldout"]["exact"], ar["groups"]["heldout"]["n"],
             clauses["C_heldout_arith"]))
    rows = ar["groups"]["heldout"].get("rows")
    if rows:
        clean = [r for r in rows if r["q"] != "What is 17 + 5?"]
        print("     clean-9 (17+5 excluded): %d/%d  [C_all10 stays the gate]"
              % (sum(bool(r.get("ok")) for r in clean), len(clean)))
print("VERDICT:", verdict)
print("OUTCOME: ANSCOVK2048S3_%s" % verdict)
