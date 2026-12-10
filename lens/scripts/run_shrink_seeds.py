#!/usr/bin/env python3
"""run_shrink_seeds.py - is the "38% of the concept layer can be deleted" result a property or a seed?

The published shrink claim was measured on ONE seed, and STATUS.md says so in the same sentence. That is the difference
between a result and an anecdote, so this runs the identical protocol on several seeds and reports mean +- spread of:
  * how many neurons can be deleted inside the 0.50-point tolerance,
  * how many parameters that saves,
  * and the accuracy the shrunken model reaches.
A claim that only holds on seed 0 gets retracted here rather than in a reply to a reader.

Each seed is a full independent run: fresh train/val split, fresh init, fresh fine-tune. The only thing held fixed is the
protocol itself (6 base epochs, 3 fine-tune epochs, half lr, lowest-activation-variance criterion).

RUN (confined, so it cannot touch a game):  python lens/scripts/run_shrink_seeds.py
"""
import json
import os
import subprocess
import sys

import numpy as np

PROJ = os.environ.get("GLASSNET_PROJ") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(PROJ, "lens", "runs", "image")
SEEDS = [int(s) for s in os.environ.get("SHRINK_SEEDS", "0,1,2").split(",")]
SCRIPT = os.path.join(PROJ, "lens", "scripts", "shrink_neurons_retrain.py")
PY = os.path.join(PROJ, ".venv-gpu", "bin", "python")


def main():
    env = dict(os.environ)
    for k in ("PYTHONPATH", "PYTHONHOME"):
        env.pop(k, None)
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    rows = []
    for s in SEEDS:
        e = dict(env)
        e["SHRINK_SEED"] = str(s)
        print("=== seed %d ===" % s, flush=True)
        r = subprocess.run(["nice", "-n", "19", "taskset", "-c", "5,11", PY, SCRIPT],
                           capture_output=True, text=True, env=e, cwd=PROJ)
        tail = [ln for ln in r.stdout.splitlines() if ln.strip().startswith(("k=", "the layer", "no removal"))]
        for ln in tail[-4:]:
            print("   ", ln.strip()[:150])
        path = os.path.join(OUT, "SHRINK-RETRAIN-s%d.json" % s)
        if r.returncode != 0 or not os.path.exists(path):
            print("    seed %d FAILED rc=%s: %s" % (s, r.returncode, (r.stderr or "").strip()[-200:]))
            rows.append({"seed": s, "failed": True})
            continue
        d = json.load(open(path))
        rows.append({"seed": s, "failed": False, "base_acc": d["base_acc"],
                     "largest_free_removal": d["largest_free_removal"],
                     "pct_params_saved": d["pct_params_saved_at_largest"],
                     "acc_at_largest": d["accuracy_at_largest"],
                     "concepts": d["concepts"],
                     "levels": [(x["k"], x["delta_vs_base_pts"]) for x in d["levels"]]})

    ok = [r for r in rows if not r["failed"]]
    if not ok:
        print("no seed completed")
        return 1
    ks = [r["largest_free_removal"] for r in ok]
    pct = [r["pct_params_saved"] for r in ok]
    acc = [r["acc_at_largest"] for r in ok]
    summary = {
        "seeds_run": SEEDS, "seeds_ok": len(ok),
        "largest_free_removal_mean": round(float(np.mean(ks)), 2),
        "largest_free_removal_std": round(float(np.std(ks, ddof=1)), 2) if len(ks) > 1 else 0.0,
        "largest_free_removal_values": ks,
        "pct_params_saved_mean": round(float(np.mean(pct)), 2),
        "pct_params_saved_std": round(float(np.std(pct, ddof=1)), 2) if len(pct) > 1 else 0.0,
        "acc_at_largest_mean": round(float(np.mean(acc)), 2),
        "acc_at_largest_std": round(float(np.std(acc, ddof=1)), 2) if len(acc) > 1 else 0.0,
        "per_seed": rows,
        "verdict_rule": "the claim stands if every seed removes >= 4 neurons (25% of a 16-concept layer) inside tolerance",
        "claim_stands": bool(min(ks) >= 4),
    }
    path = os.path.join(OUT, "SHRINK-RETRAIN-SEEDS.json")
    json.dump(summary, open(path, "w"), indent=1)
    print("\n%d/%d seeds ok | neurons removable %.1f +- %.1f (values %s) | params saved %.1f%% +- %.1f | "
          "acc at largest %.2f%% +- %.2f"
          % (len(ok), len(SEEDS), summary["largest_free_removal_mean"], summary["largest_free_removal_std"], ks,
             summary["pct_params_saved_mean"], summary["pct_params_saved_std"], summary["acc_at_largest_mean"],
             summary["acc_at_largest_std"]))
    print("claim stands (>=4 neurons on every seed):", summary["claim_stands"])
    print("saved", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
