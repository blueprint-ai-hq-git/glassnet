"""bench_fp16_vs_fp32.py - fair check of the speed finding (2026-12-27).

Question: is fp16 autocast HELPING on the GTX 1660 Super (no tensor cores)?
Method: same weights, same batch, alternate the two modes; report loss & grad-norm
to confirm both compute the same thing numerically.
Read-only.
"""
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from glass_layer import DEV
from glassnet_ctx import GlassNetCtx

B, T = 4, 512
torch.manual_seed(0)
m = GlassNetCtx(5656, "100M").to(DEV).train()
x = torch.randint(0, 5533, (B, T), device=DEV)
y = torch.randint(0, 5533, (B, T), device=DEV)


def one(autocast):
    m.zero_grad(set_to_none=True)
    t0 = time.time()
    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=autocast):
        logits, _ = m.forward_train(x)
        loss = torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.shape[-1]).float(), y.reshape(-1))
    loss.backward()
    torch.cuda.synchronize()
    dt = time.time() - t0
    gn = float(torch.nn.utils.clip_grad_norm_(m.parameters(), 1e9))
    return dt, float(loss), gn


# warmup both
one(True); one(False)
for tag, ac in (("fp16 autocast", True), ("fp32 no autocast", False),
                ("fp16 autocast", True), ("fp32 no autocast", False)):
    dt, ls, gn = one(ac)
    print("%-18s %.3fs -> %5.0f tok/s | loss %.6f | gradnorm %.4f"
          % (tag, dt, B * T / dt, ls, gn))
