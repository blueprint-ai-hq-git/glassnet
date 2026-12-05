#!/usr/bin/env python3
"""Apply the rule pruner to every arm of the concept-set study and tabulate before/after."""
import json, os, re, subprocess, sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "runs", "phase2_sweep", "prune_all.csv")
ARMS = [("a1 R16", "SEL12_A1.0_s%d"), ("a3 R16", "SEL12_A3.0_s%d"), ("a3 R32", "A3R32_s%d"), ("a3 R48", "A3R48_s%d"), ("a3 R8", "A3R8_s%d")]
env = dict(os.environ); env.pop("PYTHONPATH", None); env.pop("PYTHONHOME", None)
for label, pat in ARMS:
    for s in (0, 1, 2):
        ck = os.path.join(ROOT, "runs", "phase2_sweep", pat % s, "final_seed%d.npz" % s)
        if not os.path.exists(ck):
            continue
        p = subprocess.run([os.path.join(ROOT, ".venv-gpu/bin/python3"), "-u", os.path.join(ROOT, "tools/prune_rules.py"), ck],
                           capture_output=True, text=True, cwd=ROOT, env=env)
        o = p.stdout
        b = re.search(r"test accuracy BEFORE pruning: ([0-9.]+)%", o)
        a = re.search(r"test accuracy AFTER  pruning: ([0-9.]+)%\s+\(change ([+-][0-9.]+)", o)
        r = re.search(r"removed (\d+) of (\d+) rules", o)
        k = re.search(r"read now: (\d+)", o)
        if not (b and a and r and k):
            with open(OUT, "a") as f: f.write("# fail %s seed %d\n" % (label, s))
            print("FAIL", label, s, o[-300:], flush=True); continue
        with open(OUT, "a") as f:
            f.write("%s,%d,%s,%s,%s,%s,%s\n" % (label, s, b.group(1), a.group(1), a.group(2), r.group(1), k.group(1)))
        print("done %s seed %d  %.2f -> %.2f  removed %s  read %s" % (label, s, float(b.group(1)), float(a.group(1)), r.group(1), k.group(1)), flush=True)
print("PRUNE-ALL COMPLETE", flush=True)
