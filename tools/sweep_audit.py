#!/usr/bin/env python3
"""Run the re-audit over the rule-count sweep and write one CSV row per checkpoint as it completes."""
import re, subprocess, os, sys
ROOT = "/run/media/yahya/HARD DISK 4/GlassNet"
OUT = os.path.join(ROOT, "runs", "phase2_sweep", "sweep_audit.csv")
rows = []
for R in (8, 16, 24, 30):
    for S in (0, 1, 2):
        ck = os.path.join(ROOT, "runs", "phase2_sweep", "R%d_s%d" % (R, S), "final_seed%d.npz" % S)
        if not os.path.exists(ck):
            continue
        p = subprocess.run([os.path.join(ROOT, ".venv-gpu/bin/python3"), "-u", os.path.join(ROOT, "tools/phase2_reaudit.py"), ck],
                           capture_output=True, text=True, cwd=ROOT)
        out = p.stdout
        acc = re.search(r"held-out accuracy on 10000 images: ([0-9.]+)%", out)
        sp  = re.search(r"mean \|spearman\| with own label ([0-9.]+)", out)
        cf  = re.search(r"track ANOTHER feature better than their own: (\d+) of (\d+)", out)
        pr  = re.search(r"per-rule ablation: min ([+-][0-9.]+)\s+median ([+-][0-9.]+)\s+max ([+-][0-9.]+) points\s+\(dead rules: (\d+) of (\d+)\)", out)
        ad  = re.search(r"interaction ([0-9.]+)%", out)
        lf  = re.search(r"rule-pair lift: median ([0-9.]+)\s+rules below 1.0 \(concepts do not co-occur\): (\d+) of (\d+)", out)
        if not (acc and pr and ad):
            with open(OUT, "a") as f:
                f.write("# FAILED R=%d s=%d\n" % (R, S))
            continue
        line = "%d,%d,%s,%s,%s,%s,%s,%s,%s,%s\n" % (R, S, acc.group(1), sp.group(1), cf.group(1),
                                                    pr.group(2), pr.group(4), ad.group(1),
                                                    lf.group(1) if lf else "", lf.group(2) if lf else "")
        with open(OUT, "a") as f:
            f.write(line)
        print("done R=%d s=%d acc=%s median=%s dead=%s inter=%s" % (R, S, acc.group(1), pr.group(2), pr.group(4), ad.group(1)), flush=True)
print("SWEEP-AUDIT COMPLETE", flush=True)
