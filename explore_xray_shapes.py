#!/usr/bin/env python3
"""explore_xray_shapes.py - read-only: what exactly does the ctx model's X-ray return
for a short prompt (shapes of attn_probs_last, ffn ids/gates/contrib_norms)?
Also: does a manual forward (needed for feature ablation) reproduce forward_train logits?

No training, no file writes except stdout. GPU is busy with the bigpool2 run: one small
forward on a short prompt only.
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bpe import BPETokenizer
from glassnet_ctx import GlassNetCtx

CK = "lens/runs/roll-BIG-100M/best.pt"
tok = BPETokenizer.load("data/chat/tokenizer.json")
ck = torch.load(CK, map_location="cpu", weights_only=False)
m = GlassNetCtx(5656, "100M")
m.load_state_dict(ck["state_dict"])
m = m.to("cuda").eval()
print("ckpt", CK, "step", ck.get("step"), "best_val", ck.get("best_val"))

q = "What is 2 + 2?"
ids = tok.encode("<user> " + q + "<assistant>", add_bos=False)
x = torch.tensor(ids, device="cuda").unsqueeze(0)
print("prompt tokens", len(ids), ids)
with torch.no_grad():
    logits, xrays = m.forward_train(x, want_xray=True)
print("logits", tuple(logits.shape))
for li, xr in enumerate(xrays[: m.n_layers]):
    if xr is None:
        print(li, None)
        continue
    a = xr.get("attn") or {}
    pp = a.get("attn_probs_last")
    print("L%d kind=%s probs_shape=%s chunk_start=%s ids=%d gates=%d contrib=%d" % (
        li, a.get("kind"), tuple(pp.shape) if pp is not None else None, a.get("chunk_start"),
        len(xr.get("ids") or []), len(xr.get("gates") or []), len(xr.get("contrib_norms") or [])))
print("last xray keys", list(xrays[-1].keys()))
