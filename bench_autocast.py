"""bench_autocast.py - is fp16 autocast helping or HURTING on this GPU (1660S, no tensor cores)?

Compares identical steps: (a) no autocast fp32, (b) autocast fp16, (c) whole-step timing incl. opt.
Read-only.
"""
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from glass_layer import DEV
from train_balanced import sft_step
from distill_b08_session_v2 import AdamW32
from glassnet_ctx import GlassNetCtx

B, T = 4, 512
torch.manual_seed(0)
m = GlassNetCtx(5656, "100M").to(DEV).train()
opt = AdamW32(list(m.parameters()), lr=1e-4, cpu_states=False)
x = torch.randint(0, 5533, (B, T), device=DEV)
y = torch.randint(0, 5533, (B, T), device=DEV)
mk = torch.ones(B, T, device=DEV)


def step_manual(autocast):
    opt.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=autocast):
        logits, _ = m.forward_train(x)
        loss = torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.shape[-1]).float(), y.reshape(-1))
    loss.backward()
    gn = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
    opt.step()
    return float(loss), float(gn)


def run(tag, fn, n=3):
    fn()
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(n):
        out = fn()
    torch.cuda.synchronize()
    dt = (time.time() - t0) / n
    print("%-22s %.3fs/step -> %.0f tok/s | loss %s" % (tag, dt, B * T / dt, out))


run("fp32 no autocast", lambda: step_manual(False))
run("autocast fp16", lambda: step_manual(True))
run("sft_step (as used)", lambda: sft_step(m, opt, (x, y, mk), None))
print("peak VRAM %.2f GiB" % (torch.cuda.max_memory_allocated() / 2**30))
