#!/usr/bin/env python3
"""probe_dense.py - morning honest probe: what do the DENSE models say TODAY?
Read-only. Probes GLASSNET-CTX-50M-ORPO / 50M-BAL / 10M-ORPO with 5 prompts each."""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bpe import BPETokenizer
from glass_layer import RUNS
from glassnet_ctx import GlassNetCtx, GlassNetStream
CKPT = os.path.join(RUNS, "GLASSNET-CTX-50M-ORPO.pt")
CKPT2 = os.path.join(RUNS, "GLASSNET-CTX-50M-BAL.pt")
CKPT3 = os.path.join(RUNS, "GLASSNET-CTX-10M-ORPO.pt")
tok = BPETokenizer.load("data/chat/tokenizer.json")
PROBES = [
    "The capital of France is",
    "12 + 7 =",
    "<user> hi, how are you today?<assistant>",
    "<user> Explain in one sentence what water is.<assistant>",
]

for tag, path in (("50M-ORPO", CKPT), ("50M-BAL", CKPT2), ("10M-ORPO", CKPT3)):
    if not os.path.exists(path):
        print(tag, "MISSING")
        continue
    ck = torch.load(path, map_location="cpu", weights_only=False)
    size = ck.get("size", "10M")
    m = GlassNetCtx(5656, size)
    m.load_state_dict(ck["state_dict"])
    del ck
    m = m.to("cuda")
    m.eval()
    st = GlassNetStream(m, device="cuda")
    outs = []
    for p in PROBES:
        ids = tok.encode("<user> " + p if "<user>" not in p else p, add_bos=False)
        gen, _, _ = st.answer(ids, max_new=60, temperature=0.7, rep_penalty=1.15)
        outs.append("%s -> %r" % (p[:28], tok.decode(gen)))
    print("=== %s ===" % tag)
    for o in outs:
        print("  " + o, flush=True)
    del m, st
    torch.cuda.empty_cache()
