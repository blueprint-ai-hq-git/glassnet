#!/usr/bin/env python3
"""test_probe_all.py - does xray_live.probe_all work and how long does it take on 100M?

Read-only. Times glass_health and canary_ns separately so we know the cost of the
training X-ray before wiring it into train_pool.py.
"""
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xray_live
from glassnet_ctx import GlassNetCtx

ck = torch.load("lens/runs/roll-BIG2-100M/best.pt", map_location="cpu", weights_only=False)
m = GlassNetCtx(5656, "100M")
m.load_state_dict(ck["state_dict"])
m = m.to("cuda").eval()
print("ckpt step", ck.get("step"), "best_val", ck.get("best_val"))
t0 = time.time()
h = xray_live.glass_health(m)
print("glass_health %.1fs %s" % (time.time() - t0, json.dumps(h)))
t0 = time.time()
try:
    c = xray_live.canary_ns(m)
    print("canary_ns %.1fs %s" % (time.time() - t0, json.dumps(c)))
except Exception as e:
    print("canary_ns FAILED after %.1fs: %r" % (time.time() - t0, e))
m.train()
print("vram used MiB", round(torch.cuda.memory_allocated() / 2 ** 20))
