#!/usr/bin/env python3
"""smoke_plain_train.py - does the PlainFFN twin actually TRAIN (gradients, AdamW32 step)?

Small and cheap: batch 2 x 64 tokens, 3 optimizer steps, AdamW32 with cpu_states=True so it
adds almost no VRAM while the real trainer is running. Run with GLASSNET_PLAIN_FFN=1.
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from glassnet_ctx import GlassNetCtx
from distill_b08_session_v2 import AdamW32
from train_balanced import sft_step

print("GLASSNET_PLAIN_FFN =", os.environ.get("GLASSNET_PLAIN_FFN"))
dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(0)
m = GlassNetCtx(5656, "100M").to(dev)
print("params", sum(p.numel() for p in m.parameters()), "ffn", type(m.blocks[0].ffn).__name__)
opt = AdamW32(list(m.parameters()), lr=1e-4, cpu_states=True)
rng = np.random.default_rng(0)
x = torch.tensor(rng.integers(6, 5656, (2, 64)), device=dev)
y = torch.tensor(rng.integers(6, 5656, (2, 64)), device=dev)
mask = torch.ones(2, 64, device=dev)
for i in range(3):
    loss, k = sft_step(m, opt, (x, y, mask), None)
    print("step", i, "loss %.4f" % loss, "tok", k)
gn = sum(float(p.grad.abs().sum()) for p in m.parameters() if p.grad is not None)
print("total |grad| after last step %.3f" % gn)
print("vram MiB %.0f" % (torch.cuda.memory_allocated() / 2 ** 20) if dev == "cuda" else "cpu")
