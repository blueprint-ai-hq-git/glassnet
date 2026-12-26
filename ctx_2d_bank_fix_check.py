#!/usr/bin/env python3
"""ctx_2d_bank_fix_check.py - 2026-12-26: measure the impact of the 2D-bank reshape bug in
glassnet_ctx.py (fixed today).

Bug: CtxBlock.attention's shared-bank branch (lat_f.dim()==2, used by forward_train when B==1,
i.e. every single-chunk training row <= 512 tokens) reshaped the (c,512) bank as
view(1,N_HEADS,c,hd) - head-major over a token-major layout, scrambling tokens across heads.
forward_train(B>=2) and BatchCached (eval_speech.py / the generator) use the per-row branch
keys.view(B,c,N_HEADS,hd).transpose(1,2). After the fix both branches agree:
forward_train(B=1) vs BatchCached prefill max|diff| = 0.0 (was 13.28).
"""
import json
import sys

import torch

sys.path.insert(0, ".")
from glassnet_ctx import GlassNetCtx
from bpe import BPETokenizer

tok = BPETokenizer.load("data/chat/tokenizer.json")
rows = [json.loads(l) for l in open("data/pool10M/pool.jsonl")]
chat = [r for r in rows if r.get("src") in ("smol-magpie-ultra", "oasst2")]
for name, rs in (("all pool10M rows", rows), ("chat-track rows (magpie+oasst)", chat)):
    n = len(rs)
    k = sum(1 for r in rs if r["ntok"] <= 512)
    print("%s: %d/%d = %.1f%% are <=512 tok -> forward_train B=1 -> old 2D bank branch"
          % (name, k, n, 100.0 * k / n))

vchat = [json.loads(l)["text"] for l in open("data/pool10M/pool.jsonl")
         if json.loads(l)["src"] in ("smol-magpie-ultra", "oasst2")]
vals = [tok.encode(t, add_bos=False) for t in vchat[-16:]]


def valce(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = GlassNetCtx(5656, "100M")
    m.load_state_dict(ck["state_dict"])
    m = m.to("cuda").eval()
    tot = n = 0
    with torch.no_grad():
        for ids in vals:
            if len(ids) < 3:
                continue
            x = torch.tensor(ids[:-1], device="cuda").unsqueeze(0)
            y = torch.tensor(ids[1:], device="cuda")
            lg = m.forward_train(x)[0][0]
            tot += float(torch.nn.functional.cross_entropy(lg.float(), y))
            n += 1
    del m
    torch.cuda.empty_cache()
    return tot / max(1, n)


for name in ("roll-CLEAN-CHAT-100M", "roll-SHORTBASE-SHORTP-100M"):
    print("FIXED-path held-out chat CE %s/best.pt: %.4f" % (name, valce("lens/runs/%s/best.pt" % name)))
