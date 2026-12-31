#!/usr/bin/env python3
"""Re-grade the INTERPCTRL final.pt eval from the RAW probe_arith2 log and score the
pre-registered bets (lens/runs/INTERPCTRL-PREDICTIONS.txt) against the measured numbers.

Read-only: reads interpctrl_final_arith.txt / interpctrl_final_gate.txt /
interpctrl_final_probe.txt / INTERPCTRL-FINAL-ARITH.json, writes
lens/runs/INTERPCTRL-FINAL-VERDICT.txt. No weights, no checkpoints touched.

Parser note: in probe_arith2 output the "== group: exact k/n" line CLOSES the block it
names, so lines are accumulated until the header appears.
"""
import json
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RUNS = os.path.join(ROOT, "lens", "runs")

arith_txt = os.path.join(RUNS, "interpctrl_final_arith.txt")
arith_json = os.path.join(RUNS, "INTERPCTRL-FINAL-ARITH.json")
gate_txt = os.path.join(RUNS, "interpctrl_final_gate.txt")
probe_txt = os.path.join(RUNS, "interpctrl_final_probe.txt")
out_path = os.path.join(RUNS, "INTERPCTRL-FINAL-VERDICT.txt")

blocks = {}
cur = []
hdr2 = re.compile(r"^== (\w+): exact (\d+)/(\d+)$")
for line in open(arith_txt, encoding="utf-8"):
    s = line.strip()
    m = hdr2.match(s)
    if m:
        blocks[m.group(1)] = (cur, int(m.group(2)), int(m.group(3)))
        cur = []
        continue
    if s.startswith("What is "):
        cur.append(s)

problems = []
regraded = {}
for g in ("table20", "interp", "extrap"):
    rows, k, n = blocks.get(g, ([], 0, 0))
    exact = sum(1 for r in rows if re.search(r"\bOK\b\s+'", r))
    if exact != k or len(rows) != n:
        problems.append(f"{g}: raw lines give {exact}/{len(rows)}, header says {k}/{n}")
    regraded[g] = exact

j = json.load(open(arith_json, encoding="utf-8"))
for g in ("table20", "interp", "extrap"):
    jv = j["groups"][g]["exact"]
    jn = j["groups"][g]["n"]
    if jv != regraded[g]:
        problems.append(f"{g}: JSON says {jv}, raw log gives {regraded[g]}")
    if jn != blocks[g][2]:
        problems.append(f"{g}: JSON n={jn}, raw log n={blocks[g][2]}")

# gate results from the VERDICT lines
def parse_verdict(path):
    txt = open(path, encoding="utf-8").read()
    n_stop = txt.count("stopped_by_eos=True")
    n_q = len(re.findall(r"^Q: ", txt, flags=re.M))
    loops = sum(1 for m in re.finditer(r"loop_fraction=([0-9.]+)", txt) if float(m.group(1)) > 0)
    return n_stop, n_q, loops

g_stop, g_q, g_loops = parse_verdict(gate_txt)
p_stop, p_q, p_loops = parse_verdict(probe_txt)

# pre-registered bets (constants copied from INTERPCTRL-PREDICTIONS.txt)
preds = [
    ("P1 interp exact >= 8/10", regraded["interp"] >= 8, f"measured {regraded['interp']}/10"),
    ("P2 table20 >= 6/14", regraded["table20"] >= 6, f"measured {regraded['table20']}/14"),
    ("P3 extrap <= 2/10", regraded["extrap"] <= 2, f"measured {regraded['extrap']}/10"),
    ("P4 speech stop >= 4/5 and loops <= 1/5",
     (g_stop >= 4 and g_loops <= 1), f"measured stop {g_stop}/5, loops {g_loops}/5"),
]
falsifier = regraded["interp"] <= 2
out = []
out.append("INTERPCTRL FINAL (step 4000) - re-graded from raw logs + pre-registered bets")
out.append(f"ckpt: {j.get('ckpt')} | step: {j.get('step')}")
out.append(f"regraded exact: table20 {regraded['table20']}/14, interp {regraded['interp']}/10, extrap {regraded['extrap']}/10")
out.append(f"gate (eval_speech): stop_by_eos {g_stop}/{g_q}, loops {g_loops}/{g_q}")
out.append(f"probe_chat: stop_by_eos {p_stop}/{p_q}, loops {p_loops}/{p_q}")
out.append(
    "interp hits: " + ", ".join(
        r.split("want")[0].strip().replace("What is ", "").rstrip("?") for r in blocks["interp"][0] if re.search(r"\bOK\b\s+'", r)
    )
)
out.append("")
for name, ok, meas in preds:
    out.append(f"{'PASS' if ok else 'FAIL'}  {name}  ({meas})")
out.append("")
out.append(f"FALSIFIER (interp <= 2/10 -> capacity failure): {'FIRED' if falsifier else 'NOT FIRED'}")
out.append(
    "Reading: the 48 withheld pairs ARE partially learnable (0/10 -> 4/10) but P1 bet >=8/10 and missed;"
    " so 'coverage gap, not capacity ceiling' holds in direction, not in strength."
)
out.append(f"problems: {len(problems)}")
for p in problems:
    out.append("  PROBLEM " + p)

txt = "\n".join(out) + "\n"
open(out_path, "w", encoding="utf-8").write(txt)
print(txt)
raise SystemExit(1 if problems else 0)
