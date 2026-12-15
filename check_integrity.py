#!/usr/bin/env python3
"""check_integrity.py - post-shutdown checkpoint integrity (finite params, exact steps)."""
import gc
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from glass_layer import RUNS

FILES = ["GLASSNET-CTX-10M-BAL.pt", "GLASSNET-CTX-10M-ORPO.pt",
         "GLASSNET-CTX-50M.pt", "GLASSNET-CTX-50M-ORPO.pt"]
ok = True
for f in FILES:
    p = os.path.join(RUNS, f)
    ck = torch.load(p, map_location="cpu", weights_only=False)
    sd = ck.get("state_dict", ck.get("model", {}))
    bad = [k for k, v in sd.items() if torch.is_tensor(v) and not torch.isfinite(v.float()).all()]
    n = sum(v.numel() for k, v in sd.items() if torch.is_tensor(v))
    ok = ok and not bad
    print("%-34s | %d params | finite %s | step %s | size %.1f MB"
          % (f, n, "OK" if not bad else "BAD:%s" % bad[:3], ck.get("step", "?"),
             os.path.getsize(p) / 2**20))
    del ck, sd
    gc.collect()
print("CHECKPOINT INTEGRITY:", "PASS" if ok else "FAIL")
