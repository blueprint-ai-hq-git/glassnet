#!/usr/bin/env python3
"""Re-grade DIST1 from its RAW eval logs and score the pre-registered bets.

Read-only on results: reads
  lens/runs/dist1_final_arith.txt / dist1_final_gate.txt / dist1_final_probe.txt
  lens/runs/DIST1-FINAL-ARITH.json
  lens/runs/dist1_run.log  (last "[pool-sft] VAL step N | chat CE X | best Y" line)
(best.pt files, if present, are printed as a second row only - the bets are scored on final.pt)
writes lens/runs/DIST1-VERDICT.txt. No weights, no checkpoints touched.

Bets are the ones in lens/runs/DIST1-PREDICTIONS.txt, written before the run:
  P1 probe_all exact >= 10/11       P2 probe_clean exact >= 5/5
  P3 table20 >= 12/14               P4 interp >= 5/10
  P5 speech stop 5/5 and loops <= 1/5
  P6 held-out chat CE <= 3.30 (final)
  P7 >= 2 of the 4 wrong-at-start answers right now
     (capital of France, days in a week, Tell me about dogs, Thank you)
FALSIFIER: probe_all exact < 9/11 OR best chat CE > 3.2363 -> fact block dilutes the model, FAILED.

Same parsers as interpctrl2_verdict.py (probe exact, arith block regrade: the "== group: exact k/n"
line CLOSES its block).
"""
import json
import os
import re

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
# 7 questions NOT touched by the 1,438 new fact rows; 5 of them are checkable by the FACTS regexes.
CLEAN_RE = re.compile(
    r"what is 2 \+ 2|what is 7 \+ 8|what is 12 x 12|what colour is the sky|who wrote romeo and juliet",
    re.I,
)
# P7: the 4 answers that were wrong at start, with the criterion for "right now".
P7 = [
    ("What is the capital of France?", [r"\bparis\b"]),
    ("How many days are in a week?", [r"\b7\b", r"\bseven\b"]),
    ("Tell me about dogs", [r"\bdog"]),
    ("Thank you", [r"welcome", r"pleasure", r"happy to help", r"glad to help", r"no problem", r"anytime"]),
]
SPEECH_RE = re.compile(r"VERDICT: stop_by_eos (\d+)/(\d+) \| loops (\d+)/(\d+)")
HDR2 = re.compile(r"^== (\w+): exact (\d+)/(\d+)$")
VAL_RE = re.compile(r"^\[pool-sft\] VAL step (\d+) \| chat CE ([0-9.]+) \| best ([0-9.]+)")
START_CE = 3.2363  # roll-INTERPCTRL2-100M/final.pt held-out chat CE (DIST1-PREDICTIONS.txt)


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
    return ans


def answer_for(ans, q):
    ql = q.strip().lower()
    for k in ans:
        if k.strip().lower() == ql or ql in k.lower():
            return ans[k]
    return None


def score(ans, pairs):
    hits = []
    for q, pats in pairs:
        a = answer_for(ans, q)
        if a is not None and any(re.search(p, a.lower()) for p in pats):
            hits.append(q)
    return hits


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
                  "hits": [r.split("want")[0].strip().replace("What is ", "").rstrip("?")
                           for r in rows if re.search(r"\bOK\b\s+'", r)]}
    j = json.load(open(json_path, encoding="utf-8"))
    for g in ("table20", "interp", "extrap"):
        jv = j["groups"][g]["exact"]
        jn = j["groups"][g]["n"]
        if jv != raw[g]["exact"]:
            problems.append(f"{os.path.basename(json_path)} {g}: JSON exact {jv}, raw log {raw[g]['exact']}")
        if jn != raw[g]["n"]:
            problems.append(f"{os.path.basename(json_path)} {g}: JSON n {jn}, raw log {raw[g]['n']}")
    return raw, j


def parse_ce(log_path, problems):
    """Last VAL chat CE = final.pt CE; min over all VAL entries = best CE reached in this arm."""
    final_ce = None
    best_ce = None
    final_step = None
    if not os.path.exists(log_path):
        problems.append("missing input: lens/runs/dist1_run.log")
        return None
    for line in open(log_path, "r", errors="replace"):
        m = VAL_RE.match(line.strip())
        if not m:
            continue
        ce = float(m.group(2))
        final_ce = ce
        final_step = int(m.group(1))
        if best_ce is None or ce < best_ce:
            best_ce = ce
    if final_ce is None:
        problems.append("dist1_run.log: no VAL line found (no held-out chat CE yet)")
        return None
    return {"final_ce": final_ce, "best_ce": best_ce, "final_step": final_step}


def load_ckpt(tag, problems):
    ar_txt = os.path.join(RUNS, f"dist1_{tag}_arith.txt")
    ar_json = os.path.join(RUNS, f"DIST1-{tag.upper()}-ARITH.json")
    gate = os.path.join(RUNS, f"dist1_{tag}_gate.txt")
    probe = os.path.join(RUNS, f"dist1_{tag}_probe.txt")
    for p in (ar_txt, ar_json, gate, probe):
        if not os.path.exists(p):
            problems.append(f"missing input for {tag}: {os.path.relpath(p, ROOT)}")
            return None
    raw, j = regrade_arith(ar_txt, ar_json, problems)
    ans = parse_probe(probe)
    all_hits = score(ans, FACTS)
    clean_hits = score(ans, [f for f in FACTS if CLEAN_RE.search(f[0])])
    return {"raw": raw, "json": j, "speech": parse_speech(gate), "ans": ans,
            "probe_all": len(all_hits), "probe_all_hits": all_hits,
            "probe_clean": len(clean_hits), "probe_clean_hits": clean_hits}


problems = []
final = load_ckpt("final", problems)
best = load_ckpt("best", problems) if os.path.exists(os.path.join(RUNS, "dist1_best_arith.txt")) else None
ce = parse_ce(os.path.join(RUNS, "dist1_run.log"), problems)
if final is None or ce is None:
    print("DIST1 eval outputs not complete yet; problems:")
    for p in problems:
        print("  " + p)
    raise SystemExit(2)

r = final["raw"]
s = final["speech"]
j = final["json"]
ans = final["ans"]
out = []
out.append("DIST1 FINAL - re-graded from raw logs + pre-registered bets")
out.append(f"ckpt: {j.get('ckpt')} | step: {j.get('step')}")
out.append(f"regraded exact: table20 {r['table20']['exact']}/{r['table20']['n']}, "
           f"interp {r['interp']['exact']}/{r['interp']['n']}, extrap {r['extrap']['exact']}/{r['extrap']['n']}")
out.append(f"probe_all exact {final['probe_all']}/11 | probe_clean {final['probe_clean']}/5 "
           f"(5 clean checkable: 2+2, 7+8, 12x12, sky, Romeo; the other 2 clean questions are not regex-checkable)")
if best is not None:
    rb = best["raw"]
    out.append(f"best.pt: table20 {rb['table20']['exact']}/{rb['table20']['n']}, "
               f"interp {rb['interp']['exact']}/{rb['interp']['n']}, extrap {rb['extrap']['exact']}/{rb['extrap']['n']}, "
               f"probe_all {best['probe_all']}/11, probe_clean {best['probe_clean']}/5")
out.append(f"speech (eval_speech): stop_by_eos {s['stop_by_eos']}/{s['questions']}, loops {s['loops']}/{s['loops_den']}")
out.append(f"held-out chat CE (dist1_run.log): final {ce['final_ce']} (VAL step {ce['final_step']}), "
           f"best reached {ce['best_ce']}, start baseline {START_CE}")
out.append("probe_all hits: " + ", ".join(final["probe_all_hits"]))
out.append("interp hits: " + ", ".join(r["interp"]["hits"]))
out.append("")
p7_hits = score(ans, P7)
preds = [
    ("P1 probe_all exact >= 10/11", final["probe_all"] >= 10, f"measured {final['probe_all']}/11"),
    ("P2 probe_clean exact >= 5/5", final["probe_clean"] >= 5, f"measured {final['probe_clean']}/5"),
    ("P3 table20 >= 12/14", r["table20"]["exact"] >= 12, f"measured {r['table20']['exact']}/{r['table20']['n']}"),
    ("P4 interp >= 5/10", r["interp"]["exact"] >= 5, f"measured {r['interp']['exact']}/{r['interp']['n']}"),
    ("P5 speech stop 5/5 and loops <= 1/5",
     (s["stop_by_eos"] >= 5 and s["loops"] <= 1),
     f"measured stop {s['stop_by_eos']}/{s['questions']}, loops {s['loops']}/{s['loops_den']}"),
    ("P6 held-out chat CE <= 3.30 (final)", ce["final_ce"] <= 3.30, f"measured final CE {ce['final_ce']}"),
    ("P7 >= 2 of the 4 wrong-at-start answers right now", len(p7_hits) >= 2,
     f"measured {len(p7_hits)}/4: " + ", ".join(p7_hits)),
]
for name, ok, meas in preds:
    out.append(f"{'PASS' if ok else 'FAIL'}  {name}  ({meas})")
out.append("")
falsifier = (final["probe_all"] < 9) or (ce["best_ce"] > START_CE)
out.append(f"FALSIFIER (probe_all < 9/11 OR best chat CE > {START_CE} -> fact block dilutes the model, FAILED): "
           f"{'FIRED' if falsifier else 'NOT FIRED'}")
out.append(f"problems: {len(problems)}")
for pr in problems:
    out.append("  PROBLEM " + pr)

txt = "\n".join(out) + "\n"
open(os.path.join(RUNS, "DIST1-VERDICT.txt"), "w", encoding="utf-8").write(txt)
print(txt)
raise SystemExit(1 if problems else 0)
