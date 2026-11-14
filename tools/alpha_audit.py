#!/usr/bin/env python3
"""Audit the alpha sweep (concept-loss weight) at R=16: does more concept pressure make the names honest?"""
import re, subprocess, os
ROOT = "/run/media/yahya/HARD DISK 4/GlassNet"
OUT = os.path.join(ROOT, "runs", "phase2_sweep", "alpha_audit.csv")
for A in ("1.0", "3.0", "10.0"):
    for S in (0, 1, 2):
        ck = os.path.join(ROOT, "runs", "phase2_sweep", "A%s_s%d" % (A, S), "final_seed%d.npz" % S)
        if not os.path.exists(ck):
            with open(OUT, "a") as f: f.write("# missing %s\n" % ck)
            continue
        p = subprocess.run([os.path.join(ROOT, ".venv-gpu/bin/python3"), "-u", os.path.join(ROOT, "tools/phase2_reaudit.py"), ck],
                           capture_output=True, text=True, cwd=ROOT)
        out = p.stdout
        acc = re.search(r"held-out accuracy on 10000 images: ([0-9.]+)%", out)
        sp  = re.search(r"mean \|spearman\| with own label ([0-9.]+)", out)
        cf  = re.search(r"track ANOTHER feature better than their own: (\d+) of (\d+)", out)
        pr  = re.search(r"per-rule ablation: min ([+-][0-9.]+)\s+median ([+-][0-9.]+)\s+max ([+-][0-9.]+) points\s+\(dead rules: (\d+) of (\d+)\)", out)
        ad  = re.search(r"interaction ([0-9.]+)%", out)
        if acc and sp and pr and ad:
            with open(OUT, "a") as f:
                f.write("%s,%d,%s,%s,%s,%s,%s,%s\n" % (A, S, acc.group(1), sp.group(1), cf.group(1), pr.group(2), pr.group(4), ad.group(1)))
            print("done alpha=%s seed=%d acc=%s rho=%s misnamed=%s" % (A, S, acc.group(1), sp.group(1), cf.group(1)), flush=True)
        else:
            with open(OUT, "a") as f: f.write("# parse-fail alpha=%s seed=%d\n" % (A, S))
print("ALPHA-AUDIT COMPLETE", flush=True)
