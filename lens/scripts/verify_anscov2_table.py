#!/usr/bin/env python3
"""verify_anscov2_table.py - independent re-grade of the STATUS.md checkpoint-selection
diagnostic table (5 arms: 3 seeds' best.pt + seed 1/3 final.pt) from the RAW eval logs.

Read-only. Re-parses anscov2_*_arith.txt (per-line OK), anscov2_*_probe.txt (fact regexes),
anscov2_*_gate.txt (VERDICT line), then compares to:
  (a) the JSON summaries, and
  (b) the table rows written in STATUS.md.
Exit 0 only if every cell matches on both sides.
"""
import json
import os
import re

ROOT = "/run/media/yahya/HARD DISK 4/GlassNet"
os.chdir(ROOT)

FACTS = [
    (r"What is 2 \+ 2\?", [r"\b4\b", r"\bfour\b"]),
    (r"What is 7 \+ 8\?", [r"\b15\b", r"\bfifteen\b"]),
    (r"What is 12 x 12\?", [r"\b144\b", r"one hundred (and )?forty[- ]four"]),
    (r"What is the capital of France\?", [r"\bparis\b"]),
    (r"What is the capital of Japan\?", [r"\btokyo\b"]),
    (r"What colour is the sky\?", [r"\bblue\b"]),
    (r"How many days are in a week\?", [r"\b7\b", r"\bseven\b"]),
    (r"Who wrote Romeo and Juliet\?", [r"\bshakespeare\b"]),
    (r"What is the boiling point of water in Celsius\?", [r"\b100\b", r"\bhundred\b"]),
    (r"What is the square root of 16\?", [r"\b4\b", r"\bfour\b"]),
    (r"What do bees make\?", [r"\bhoney\b"]),
]
SPEECH_RE = re.compile(r"VERDICT: stop_by_eos (\d+)/(\d+) \| loops (\d+)/(\d+)")
GROUPS = ["table20", "interp", "extrap"]

# label, arith txt, probe txt, gate txt, arith json, STATUS table row (speech,probe,table20,interp,extrap)
ARMS = [
    ("s1 best step 5249", "lens/runs/anscov2_arith.txt", "lens/runs/anscov2_probe.txt",
     "lens/runs/anscov2_gate.txt", "lens/runs/ANSCOV2-ARITH.json", (5, 1, 1, 0, 0)),
    ("s1 final step 18000", "lens/runs/anscov2_s1final_arith.txt", "lens/runs/anscov2_s1final_probe.txt",
     "lens/runs/anscov2_s1final_gate.txt", "lens/runs/ANSCOV2-S1FINAL-ARITH.json", (5, 5, 8, 1, 2)),
    ("s2 best step 17999", "lens/runs/anscov2_s2_arith.txt", "lens/runs/anscov2_s2_probe.txt",
     "lens/runs/anscov2_s2_gate.txt", "lens/runs/ANSCOV2-S2-ARITH.json", (5, 5, 6, 0, 1)),
    ("s3 best step 16499", "lens/runs/anscov2_s3_arith.txt", "lens/runs/anscov2_s3_probe.txt",
     "lens/runs/anscov2_s3_gate.txt", "lens/runs/ANSCOV2-S3-ARITH.json", (5, 7, 7, 0, 1)),
    ("s3 final step 18000", "lens/runs/anscov2_s3final_arith.txt", "lens/runs/anscov2_s3final_probe.txt",
     "lens/runs/anscov2_s3final_gate.txt", "lens/runs/ANSCOV2-S3FINAL-ARITH.json", (5, 6, 3, 0, 1)),
]


def raw_arith(path):
    """count '*' OK lines per '== group:' section; return step from header line"""
    # the "== group: exact k/n" header CLOSES its block, so count the lines that
    # precede each header.
    out = {g: [0, 0] for g in GROUPS}
    pend = 0
    step = None
    ckpt = None
    for ln in open(path, errors="replace"):
        if ln.startswith("ckpt "):
            ckpt = ln.split()[1]
            m = re.search(r"step (\d+)", ln)
            step = int(m.group(1)) if m else None
        m = re.match(r"== (\w+): exact (\d+)/(\d+)", ln)
        if m and m.group(1) in out:
            out[m.group(1)] = [pend, int(m.group(3))]
            pend = 0
            continue
        if " want " in ln and re.search(r"\sOK\s", ln):
            pend += 1
    return out, step, ckpt


def reported_counts(path):
    """counts printed in the section headers themselves"""
    d = {}
    for ln in open(path, errors="replace"):
        m = re.match(r"== (\w+): exact (\d+)/(\d+)", ln)
        if m and m.group(1) in GROUPS:
            d[m.group(1)] = (int(m.group(2)), int(m.group(3)))
    return d


def raw_probe(path):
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
    ok = 0
    for qpat, pats in FACTS:
        hit = None
        for k in ans:
            if re.fullmatch(qpat, k.strip(), flags=re.I):
                hit = ans[k]
                break
        if hit is not None and any(re.search(p, hit.lower()) for p in pats):
            ok += 1
    return ok, len(ans)


def raw_speech(path):
    txt = open(path, errors="replace").read()
    m = None
    for m in SPEECH_RE.finditer(txt):
        pass
    if not m:
        return None
    return int(m.group(1)), int(m.group(3))


problems = []
rows = []
for label, at, pt, gt, aj, want in ARMS:
    for p in (at, pt, gt, aj):
        if not os.path.exists(p):
            problems.append("%s: missing %s" % (label, p))
    raw, step, ckpt = raw_arith(at)
    rep = reported_counts(at)
    # self-consistency: line count of OK matches the header count
    for g in GROUPS:
        if raw[g][0] != rep.get(g, (None,))[0]:
            problems.append("%s: %s OK-line count %d != header %s" % (label, g, raw[g][0], rep.get(g)))
    sp = raw_speech(gt)
    pr = raw_probe(pt)
    got = (sp[0], pr[0], rep["table20"][0], rep["interp"][0], rep["extrap"][0])
    j = json.load(open(aj))
    jgot = (j["groups"]["table20"]["exact"], j["groups"]["interp"]["exact"],
            j["groups"]["extrap"]["exact"])
    if jgot != got[2:]:
        problems.append("%s: json groups %s != raw %s" % (label, jgot, got[2:]))
    if tuple(want) != got:
        problems.append("%s: STATUS row %s != raw %s" % (label, tuple(want), got))
    if step != j.get("step"):
        problems.append("%s: raw step %s != json step %s" % (label, step, j.get("step")))
    rows.append({"arm": label, "step": step, "ckpt": ckpt, "status_row": list(want),
                 "regraded_from_raw": list(got), "json_step": j.get("step")})

res = {"n_arms": len(rows), "checks": rows, "problems": problems}
open("lens/runs/ANSCOV2-TABLE-CHECK.json", "w").write(json.dumps(res, indent=1))
print("arm                  | step  | speech probe tbl20 intrp extrp | matches STATUS")
for r in rows:
    print("%-20s | %5s |   %d/5    %d/11   %2d    %d     %d   | %s" % (
        r["arm"], r["step"], *r["regraded_from_raw"],
        "YES" if r["regraded_from_raw"] == r["status_row"] else "NO"))
print("arms checked: %d | problems: %d" % (len(rows), len(problems)))
for p in problems:
    print("  PROBLEM:", p)
raise SystemExit(1 if problems else 0)
