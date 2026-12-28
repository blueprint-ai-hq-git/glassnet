#!/usr/bin/env python3
"""snap_logits.py - logits fingerprint of the chat model on one fixed prompt (CPU).

Run BEFORE and AFTER any edit of glassnet_ctx.py: if the edit left the default path
unchanged the two files must be byte-identical (sha256 compared by the caller).

Usage: python snap_logits.py <out.npy> [ckpt] [size]
Runs on CPU on purpose - the trainer is using the GPU right now.
"""
import hashlib
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bpe import BPETokenizer
from glassnet_ctx import GlassNetCtx

out = sys.argv[1]
ck_path = sys.argv[2] if len(sys.argv) > 2 else "lens/runs/roll-BIG-100M/best.pt"
size = sys.argv[3] if len(sys.argv) > 3 else "100M"
tok = BPETokenizer.load("data/chat/tokenizer.json")
ck = torch.load(ck_path, map_location="cpu", weights_only=False)
m = GlassNetCtx(5656, size)
m.load_state_dict(ck["state_dict"])
m = m.eval()
ids = tok.encode("<user> What is 2 + 2?<assistant>", add_bos=False)
x = torch.tensor(ids).unsqueeze(0)
with torch.no_grad():
    logits, _ = m.forward_train(x)
arr = logits.float().numpy()
np.save(out, arr)
print("saved %s shape %s sha %s" % (out, arr.shape,
      hashlib.sha256(arr.tobytes()).hexdigest()[:24]))
