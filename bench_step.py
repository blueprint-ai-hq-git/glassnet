#!/usr/bin/env python3
"""bench_step.py - measure real training throughput of GlassNetCtx 100M on this GPU.

Run: python bench_step.py [batch_chunks=2,4,8] [seq=512]
Prints tokens/s for each batch size and peak VRAM. Read-only: changes nothing, saves nothing.
"""
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from glassnet_ctx import GlassNetCtx
from glass_layer import DEV
from distill_b08_session_v2 import AdamW32
from train_balanced import sft_step

SIZE = "100M"
bs_list = [int(x) for x in (sys.argv[1].split(",") if len(sys.argv) > 1 else ["2", "4", "8"])]
T = int(sys.argv[2]) if len(sys.argv) > 2 else 512

torch.manual_seed(0)
m = GlassNetCtx(5656, SIZE).to(DEV)
m.train()
opt = AdamW32(list(m.parameters()), lr=1e-4, cpu_states=False)
print("device=%s size=%s seq=%d params=%.1fM" % (DEV, SIZE, T, sum(p.numel() for p in m.parameters()) / 1e6))
for B in bs_list:
    x = torch.randint(0, 5533, (B, T), device=DEV)
    y = torch.randint(0, 5533, (B, T), device=DEV)
    mk = torch.ones(B, T, device=DEV)
    # warmup
    sft_step(m, opt, (x, y, mk), None)
    torch.cuda.synchronize()
    n = 4
    t0 = time.time()
    for _ in range(n):
        loss, k = sft_step(m, opt, (x, y, mk), None)
    torch.cuda.synchronize()
    dt = (time.time() - t0) / n
    peak = torch.cuda.max_memory_allocated() / 2**30
    print("batch_chunks=%d tokens/step=%d step=%.2fs -> %.0f tok/s | peak VRAM %.2f GiB"
          % (B, B * T, dt, B * T / dt, peak))
    torch.cuda.reset_peak_memory_stats()
    del x, y, mk
    torch.cuda.empty_cache()
