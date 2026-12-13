#!/usr/bin/env python3
"""inventory_night.py - full checkpoint inventory with load verification (read-only)."""
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from glass_layer import RUNS

sizes = {"1M": "1M", "10M": "10M", "50M": "50M", "100M": "100M"}
rows = []
for path, dirs, files in os.walk(RUNS):
    for f in sorted(files):
        if f.endswith(".pt") or f.endswith(".json"):
            full = os.path.join(path, f)
            sz = os.path.getsize(full) / 2**20
            step = val = finite = nparams = load = "-"
            if f.endswith(".pt"):
                try:
                    t0 = time.time()
                    ck = torch.load(full, map_location="cpu", weights_only=False)
                    step = str(ck.get("step", "?"))
                    val = ("%.4f" % ck["best_val"]) if isinstance(ck.get("best_val"), float) else str(ck.get("best_val", "?"))
                    sd = ck.get("state_dict", ck.get("model", ck))
                    if isinstance(sd, dict) and sd and all(torch.is_tensor(v) for v in sd.values()):
                        nparams = str(sum(v.numel() for v in sd.values()))
                        finite = "YES" if all(torch.isfinite(v.float()).all() for v in sd.values()) else "NO(NAN!)"
                    has_opt = "opt" in ck
                    load = "OK(%.1fs)%s" % (time.time() - t0, "+opt" if has_opt else "")
                except Exception as e:
                    load = "FAIL: %s" % e
            rows.append((full.replace(RUNS, "lens/runs"), "%.1f MB" % sz, step, val, finite, nparams, load))
print("path | size | step | best_val | finite | params | load")
for r in rows:
    print(" | ".join(r))
