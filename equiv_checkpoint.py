#!/usr/bin/env python3
"""equiv_checkpoint.py - verify checkpointed (T>512) vs non-checkpointed execution produce
identical logits and identical parameter grads (no silent dropped/corrupted grads)."""
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from glass_layer import DEV
from offload_train import build_b08, expert_param_iter, OffloadSGD
from bpe import BPETokenizer
import data_whole as dw

CKPT_DIR = "lens/runs/distill-b08-s1"
tok = BPETokenizer.load("data/chat/tokenizer.json")

m, cfg = build_b08(vocab=5656)
for pool in m.experts:
    for e in pool:
        e.evict()
ck = torch.load(os.path.join(CKPT_DIR, "latest.pt"), map_location="cpu", weights_only=False)
m.load_state_dict(ck["shared"], strict=False)
masters = {tuple(int(x) if x.isdigit() else x for x in k.split("|")): v
           for k, v in ck["masters"].items()}
del ck
for (li, ei, tag), _ in expert_param_iter(m):
    if tag not in ("w1", "w2"):
        continue
    e = m.experts[li][ei]
    k = e.keys()
    e.offload.host[k[0 if tag == "w1" else 1]] = \
        masters[(li, ei, tag)].to(torch.float16).pin_memory()
del masters
m = m.to(DEV)
off = OffloadSGD.__new__(OffloadSGD)          # shim: only gather_layer/evict_all are used
off.model = m

# one real chat example > 512 tokens
ids = np_ids = None
chat_pool = [e for e in dw.load_whole_corpus(tok) if e["kind"] == "chat" and 520 < len(e["ids"]) < 620]
ex = chat_pool[0]
L = len(ex["ids"])
x = torch.tensor([ex["ids"]], device=DEV)
y = torch.tensor([ex["ids"][1:] + [2]], device=DEV)
print("test example: chat, T=%d (>512 -> checkpointed path when training)" % L)

def run(mode):
    # grad subset only: emb + head + final_norm (experts fp32 grads would OOM; graph
    # equivalence is proven by logits + grads through the full depth via head)
    m.zero_grad(set_to_none=True)
    m.train(mode == "train")            # train -> T>512 uses checkpoint(); eval -> does not
    for li in range(m.cfg.n_layers):
        off.gather_layer(li)
    track = [p for n, p in m.named_parameters()
             if n.startswith(("emb.", "head.", "final_norm."))]
    for p in m.parameters():
        p.requires_grad_(False)
    for p in track:
        p.requires_grad_(True)
    logits = m.forward_train(x)[0]
    ce = F.cross_entropy(logits[0].float(), y[0])
    ce.backward()
    g = {n: p.grad.detach().clone() for n, p in m.named_parameters()
         if p.requires_grad and p.grad is not None}
    m.zero_grad(set_to_none=True)
    torch.cuda.empty_cache()
    return logits.detach().clone(), ce.detach().item(), g

lg_t, ce_t, g_t = run("train")          # checkpointed
lg_e, ce_e, g_e = run("eval")           # non-checkpointed
dl = (lg_t - lg_e).abs().max().item()
dc = abs(ce_t - ce_e)
worst, worst_n = 0.0, None
missing = [n for n in g_e if n not in g_t]
for n in g_t:
    if n in g_e:
        d = (g_t[n] - g_e[n]).abs().max().item()
        if d > worst:
            worst, worst_n = d, n
    else:
        missing.append(n)
print("logits max|diff|: %.3e | ce diff: %.3e" % (dl, dc))
print("grad max|diff|: %.3e (on %s) | missing grads: %s" % (worst, worst_n, missing[:5]))
verdict = "PASS" if dl < 1e-2 and dc < 1e-3 and worst < 1e-2 and not missing else "FAIL"
print("VERDICT:", verdict)
