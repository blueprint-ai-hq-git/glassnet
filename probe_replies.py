#!/usr/bin/env python3
"""probe_replies.py - morning check: what does the step-3661 model actually SAY?
Read-only, 5 raw replies, same settings as night checks (temp 0.7, rep 1.15, breaker)."""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from glass_layer import DEV
from bpe import BPETokenizer
from offload_train import build_b08, expert_param_iter
from distill_b08_session_v2 import OffloadSGD32

CKPT_DIR = "lens/runs/distill-b08-s1"
tok = BPETokenizer.load("data/chat/tokenizer.json")
m, cfg = build_b08(vocab=5656)
for pool in m.experts:
    for e in pool:
        e.evict()
off = OffloadSGD32(m, lr=1e-4)
ck = torch.load(os.path.join(CKPT_DIR, "latest.pt"), map_location="cpu", weights_only=False)
m.load_state_dict(ck["shared"], strict=False)
print("loaded checkpoint step", ck["step"], flush=True)
masters = {tuple(int(x) if x.isdigit() else x for x in k.split("|")): v
           for k, v in ck["masters"].items()}
ck_step = ck["step"]
del ck
for (li, ei, tag), _ in expert_param_iter(m):
    off.masters[(li, ei, tag)] = masters[(li, ei, tag)].float()
off.refresh_hosts()
del masters
m = m.to(DEV).eval()

PROBES = [
    "The capital of France is",
    "12 + 7 =",
    "<user> hi, how are you today?<assistant>",
    "<user> Explain in one sentence what water is.<assistant>",
    "Once upon a time",
]
for probe in PROBES:
    gen = torch.tensor([tok.encode(probe, add_bos=False)], device=DEV)
    seen = []
    for _ in range(60):
        with torch.no_grad():
            lg = m.forward_train(gen)[0]
        nl = lg[0, -1].float().clone()
        for t in seen[-8:]:
            nl[t] /= 1.15
        nt = int(torch.multinomial(torch.softmax(nl / 0.7, -1), 1))
        if nt == 2:
            break
        seen.append(nt)
        gen = torch.cat([gen, torch.tensor([[nt]], device=DEV)], dim=1)
    print("PROBE[%s] -> %r" % (probe[:30], tok.decode(gen[0].tolist())), flush=True)
print("done | step %s | 0 NaN shared check: %s" % (ck_step, bool(
    all(torch.isfinite(p.data).all() for p in m.parameters()))))
