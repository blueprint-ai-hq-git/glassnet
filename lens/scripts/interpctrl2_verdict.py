#!/usr/bin/env python3
"""Re-grade INTERPCTRL2 from its RAW eval logs and score the pre-registered bets.

Read-only: reads
  lens/runs/interpctrl2_final_arith.txt / interpctrl2_final_gate.txt / interpctrl2_final_probe.txt
  lens/runs/INTERPCTRL2-FINAL-ARITH.json
  (best.pt files, if present, are printed as a second row only - the bets are scored on final.pt)
writes lens/runs/INTERPCTRL2-VERDICT.txt. No weights, no checkpoints touched.

Same parsers as anscov2_final_compare.py (probe exact) and interpctrl_final_verdict.py
(arith block regrade: the "== group: exact k/n" line CLOSES its block).
Bets are the ones in lens/runs/INTERPCTRL2-PREDICTIONS.txt, written before the run:
  P1 interp >= 8/10 at final.pt ; P2 table20 >= 6/14 ; P3 probe exact >= 5/11
  P4 speech stop >= 4/5 AND loops <= 1/5 ; P5 extrap <= 2/10
FALSIFIER: interp <= 5/10 at final.pt -> "more coverage rows" is NOT the lever.
"""
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RUNS = os.path.join(ROOT, "lens", "runs")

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
HDR2 = re.compile(r"^== (\w+): exact (\d+)/(\d+)$")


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


def regrade_arith(txt_path, json_path, problems):
    blocks = {}
    cur = []
    for line in open(txt_path, encoding="utf-8"):
        s = line.strip()
        m = HDR2.match(s)
        if m:
            blocks[m.group(1)] = (cur, int(m.group(2)), int(m.group(3)))
            cur = []
            continue
        if s.startswith("What is "):
            cur.append(s)
    raw = {}
    for g in ("table20", "interp", "extrap"):
        rows, k, n = blocks.get(g, ([], 0, 0))
        exact = sum(1 for r in rows if re.search(r"\bOK\b\s+'", r))
        if exact != k or len(rows) != n:
            problems.append(f"{os.path.basename(txt_path)} {g}: raw lines give {exact}/{len(rows)}, header says {k}/{n}")
        raw[g] = {"exact": exact, "n": n or len(rows),
                  "hits": [r.split("want")[0].strip().replace("What is ", "").rstrip("?") for r in rows if re.search(r"\bOK\b\s+'", r)]}
    j = json.load(open(json_path, encoding="utf-8"))
    for g in ("table20", "interp", "extrap"):
        jv = j["groups"][g]["exact"]
        jn = j["groups"][g]["n"]
        if jv != raw[g]["exact"]:
            problems.append(f"{os.path.basename(json_path)} {g}: JSON exact {jv}, raw log {raw[g]['exact']}")
        if jn != raw[g]["n"]:
            problems.append(f"{os.path.basename(json_path)} {g}: JSON n {jn}, raw log {raw[g]['n']}")
    return raw, j


def load_ckpt(tag, problems):
    ar_txt = os.path.join(RUNS, f"interpctrl2_{tag}_arith.txt")
    ar_json = os.path.join(RUNS, f"INTERPCTRL2-{tag.upper()}-ARITH.json")
    gate = os.path.join(RUNS, f"interpctrl2_{tag}_gate.txt")
    probe = os.path.join(RUNS, f"interpctrl2_{tag}_probe.txt")
    for p in (ar_txt, ar_json, gate, probe):
        if not os.path.exists(p):
            problems.append(f"missing input for {tag}: {os.path.relpath(p, ROOT)}")
            return None
    raw, j = regrade_arith(ar_txt, ar_json, problems)
    return {"raw": raw, "json": j, "speech": parse_speech(gate), "probe": parse_probe(probe)}


problems = []
final = load_ckpt("final", problems)
best = load_ckpt("best", problems) if os.path.exists(os.path.join(RUNS, "interpctrl2_best_arith.txt")) else None
if final is None:
    print("INTERPCTRL2 eval outputs not complete yet; problems:")
    for p in problems:
        print("  " + p)
    raise SystemExit(2)

r = final["raw"]
s = final["speech"]
p = final["probe"]
j = final["json"]
out = []
out.append("INTERPCTRL2 FINAL - re-graded from raw logs + pre-registered bets")
out.append(f"ckpt: {j.get('ckpt')} | step: {j.get('step')}")
out.append(f"regraded exact: table20 {r['table20']['exact']}/{r['table20']['n']}, "
           f"interp {r['interp']['exact']}/{r['interp']['n']}, extrap {r['extrap']['exact']}/{r['extrap']['n']}")
if best is not None:
    rb = best["raw"]
    out.append(f"best.pt for reference: table20 {rb['table20']['exact']}/{rb['table20']['n']}, "
               f"interp {rb['interp']['exact']}/{rb['interp']['n']}, extrap {rb['extrap']['exact']}/{rb['extrap']['n']}, "
               f"probe exact {best['probe']['exact_count']}/11, stop {best['speech']['stop_by_eos']}/{best['speech']['questions']}")
out.append(f"speech (eval_speech): stop_by_eos {s['stop_by_eos']}/{s['questions']}, loops {s['loops']}/{s['loops_den']}")
out.append(f"probe_chat: exact {p['exact_count']}/11, n_questions {p['n_questions']}")
out.append("interp hits: " + ", ".join(r["interp"]["hits"]))
out.append("")
preds = [
    ("P1 interp exact >= 8/10", r["interp"]["exact"] >= 8, f"measured {r['interp']['exact']}/{r['interp']['n']}"),
    ("P2 table20 >= 6/14", r["table20"]["exact"] >= 6, f"measured {r['table20']['exact']}/{r['table20']['n']}"),
    ("P3 probe exact >= 5/11", p["exact_count"] >= 5, f"measured {p['exact_count']}/11"),
    ("P4 speech stop >= 4/5 and loops <= 1/5",
     (s["stop_by_eos"] >= 4 and s["loops"] <= 1), f"measured stop {s['stop_by_eos']}/{s['questions']}, loops {s['loops']}/{s['loops_den']}"),
    ("P5 extrap <= 2/10", r["extrap"]["exact"] <= 2, f"measured {r['extrap']['exact']}/{r['extrap']['n']}"),
]
for name, ok, meas in preds:
    out.append(f"{'PASS' if ok else 'FAIL'}  {name}  ({meas})")
out.append("")
falsifier = r["interp"]["exact"] <= 5
out.append(f"FALSIFIER (interp <= 5/10 at final.pt -> coverage rows NOT the lever): {'FIRED' if falsifier else 'NOT FIRED'}")
out.append(f"problems: {len(problems)}")
for pr in problems:
    out.append("  PROBLEM " + pr)

txt = "\n".join(out) + "\n"
open(os.path.join(RUNS, "INTERPCTRL2-VERDICT.txt"), "w", encoding="utf-8").write(txt)
print(txt)
raise SystemExit(1 if problems else 0)
