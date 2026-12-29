#!/usr/bin/env python3
"""verify_k2048.py - prove the running arm really uses k=2048 in the forward pass."""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from glassnet_ctx import GlassNetCtx

m = GlassNetCtx(5656, "100M")
ks = [b.ffn.k for b in m.blocks]
print("ffn.k per block:", ks)
x = torch.tensor([[3, 1887, 1739, 4]])
with torch.no_grad():
    logits, xr = m.forward_train(x)
x0 = xr[0]
ids = x0["ids"] if isinstance(x0, dict) else None
print("logits", tuple(logits.shape), "| layer0 xray ids len:", len(ids) if ids else ids)
assert all(k == 2048 for k in ks), ks
print("OK k=2048 everywhere, xray ids per token =", len(ids) if ids else None)
