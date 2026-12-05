#!/usr/bin/env python3
"""Linear-rule ladder: every previous R/alpha calibration was done with SIGMOID rules, so it does not transfer. Retrain the
grid with linear rules, prune each arm, and measure accuracy, concept honesty and concept influence in one pass."""
import os, re, subprocess, sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "runs", "phase2_sweep", "linear_ladder.csv")
PY = os.path.join(ROOT, ".venv-gpu/bin/python3")
ENV = dict(os.environ)
ENV.pop("PYTHONPATH", None); ENV.pop("PYTHONHOME", None)
ENV["GLASSNET_CONCEPTS"] = os.path.join(ROOT, "data", "concepts_sel12.npz")
ENV["GLASSNET_CONCEPTS_META"] = os.path.join(ROOT, "data", "concepts_sel12.json")

def run(args, env=None):
    p = subprocess.run(args, capture_output=True, text=True, cwd=ROOT, env=env or ENV)
    return p.stdout + p.stderr

for R in (16, 32, 48):
    for A in ("1.0", "3.0"):
        for s in (0, 1, 2):
            tag = "L_A%s_R%d_s%d" % (A, R, s)
            tr = run([PY, "gates/phase2_train.py", "--R", str(R), "--K", "12", "--alpha", A,
                      "--rule_linear", "--seeds", str(s), "--epochs", "10", "--tag", tag])
            m = re.search(r"post-prune ([0-9.]+)%", tr)
            if not m:
                with open(OUT, "a") as f: f.write("# train-fail %s\n" % tag)
                print("train-fail", tag, tr[-200:], flush=True); continue
            ck = os.path.join(ROOT, "runs", "phase2_sweep", tag, "final_seed%d.npz" % s)
            pr = run([PY, "tools/prune_rules.py", ck])
            before = re.search(r"BEFORE pruning: ([0-9.]+)%", pr)
            after = re.search(r"AFTER  pruning: ([0-9.]+)%", pr)
            kept = re.search(r"read now: (\d+)", pr)
            au = run([PY, "tools/phase2_reaudit.py", ck])
            rho = re.search(r"mean \|spearman\| with own label ([0-9.]+)", au)
            mis = re.search(r"track ANOTHER feature better than their own: (\d+) of", au)
            ex = run([PY, "tools/explain_image.py", ck, "0", "--pruned"])
            inf = [float(x) for x in re.findall(r"changes the predicted class on\s+([0-9.]+)%", ex)]
            if not (before and after and kept and rho and inf):
                with open(OUT, "a") as f: f.write("# measure-fail %s\n" % tag)
                print("measure-fail", tag, flush=True); continue
            row = "%s,%d,%d,%s,%s,%s,%s,%s,%s,%s,%s\n" % (
                A, R, s, m.group(1), before.group(1), after.group(1), kept.group(1), rho.group(1),
                mis.group(1) if mis else "", min(inf), round(sum(inf) / len(inf), 2))
            with open(OUT, "a") as f: f.write(row)
            print("done A=%s R=%d s=%d acc %s -> pruned %s, kept %s, rho %s, min inf %s"
                  % (A, R, s, before.group(1), after.group(1), kept.group(1), rho.group(1), min(inf)), flush=True)
print("LINEAR-LADDER COMPLETE", flush=True)
