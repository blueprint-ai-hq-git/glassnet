#!/usr/bin/env python3
"""verify_stream_train_step.py - does the streaming trainer compute what forward_train computes?

2026-12-31: stream_train_step ran each local block as qkv(h) with no n1 and no FFN (the same
bug class found today in GlassNetStream._run_local). This script checks the fix on CPU:
same 64-token chunk, same weights -> forward_train logits vs stream_train_step logits.
Run: python verify_stream_train_step.py
"""
import os
import sys

os.environ.setdefault("GLASSNET_TOPK", "2048")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from glassnet_ctx import GlassNetCtx, GlassNetStream, stream_train_step

torch.manual_seed(0)
m = GlassNetCtx(5656, "100M")
ck = torch.load("lens/runs/roll-ANSCOVK2048-100M/best.pt", map_location="cpu", weights_only=False)
m.load_state_dict(ck["state_dict"])
m.eval()
dev = torch.device("cpu")
T = 64
ids = torch.randint(3, 5000, (T,)).tolist()

with torch.no_grad():
    lg, _ = m.forward_train(torch.tensor(ids, dtype=torch.long).unsqueeze(0))   # (1, T, V)
    ref = lg[0, -1].float()

st = GlassNetStream(m, capacity=1024, device=dev, gpu_keep=64)
targets = ids[1:] + [2]
mask = [1.0] * T
lv, aux = stream_train_step(m, st, ids, targets, mask, ret_out=True)
got = aux["logits_last"].float()
d = (ref - got).abs().max().item()
print("loss %.4f | max |forward_train - stream_train_step| last-token logits = %.6f" % (lv, d))
print("argmax forward_train %d vs stream_train_step %d" % (int(ref.argmax()), int(got.argmax())))
print("VERDICT:", "MATCH" if d < 1e-2 else "MISMATCH")
