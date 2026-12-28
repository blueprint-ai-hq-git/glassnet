#!/usr/bin/env python3
"""check_plain_twin.py - the matched black-box control for the chat line (PlainFFN).

Run in two modes:
  python check_plain_twin.py            -> assert the default (GlassLayer) path is untouched and
                                           print the parameter counts of the two twins
  GLASSNET_PLAIN_FFN=1 python ...       -> build the plain twin, run one forward
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from glassnet_ctx import GlassNetCtx

plain = os.environ.get("GLASSNET_PLAIN_FFN") == "1"
m = GlassNetCtx(5656, "100M")
n = sum(p.numel() for p in m.parameters())
ffn = m.blocks[0].ffn
print("mode=%s  100M params=%d (%.2fM)  ffn class=%s  ffn params=%d"
      % ("PLAIN" if plain else "GLASS", n, n / 1e6, type(ffn).__name__,
         sum(p.numel() for p in ffn.parameters())))
print("has g_scale:", hasattr(ffn, "g_scale"))
x = torch.tensor([[3, 1887, 1739, 4]])
with torch.no_grad():
    lg, xr = m.forward_train(x)
print("forward ok:", tuple(lg.shape), "xray entries:", sum(1 for z in xr if z))
