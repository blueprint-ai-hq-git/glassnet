#!/usr/bin/env python3
"""explain_sweep.py - how much of the answer do the GlassLayer features actually carry?

explain_chat.py showed one answer ('It') with the top-3 features per layer switched off:
logit 15.205 -> 14.968 (drop 0.237, i.e. 1.6% of the score). That is small. This script
sweeps the fraction of active features ablated (ranked by contribution) and compares it
with a random ablation of the same size, so the claim "the X-ray shows the cause" gets a
number instead of a sentence.

For one prompt, at the answer position:
   base logit of the top-1 token
   for n in [1, 3, 10, 30, 100, 300, all]:  ablate the top-n features per layer
                                             ablate n random features per layer (5 seeds)
   report the drop and the new top-1 token.

Usage: python explain_sweep.py [--ckpt ...] [--q "What is 2 + 2?"] [--out file.json]
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bpe import BPETokenizer
from glassnet_ctx import GlassNetCtx


def run(m, tok, q, dev):
    ids = tok.encode("<user> " + q + "<assistant>", add_bos=False)
    x = torch.tensor(ids, device=dev).unsqueeze(0)
    last = x.shape[1] - 1
    with torch.no_grad():
        logits, xrays = m.forward_train(x, want_xray=True)
    lg = logits[0, last].float()
    ans = int(lg.argmax())
    base = float(lg[ans])

    per_layer = {}
    for li in range(m.n_layers):
        xr = xrays[li]
        if not xr or xr.get("ids") is None:
            continue
        ids_l = np.asarray(xr["ids"])
        c = np.asarray(xr["contrib_norms"][:len(ids_l)], dtype=np.float64)
        order = np.argsort(-c)
        per_layer[li] = (ids_l[order], c[order])

    def ablate(sel):  # sel: {li: ids list}
        ab = {li: {last: torch.tensor(v, dtype=torch.long, device=dev)} for li, v in sel.items() if len(v)}
        with torch.no_grad():
            return m.forward_train(x, ablate_feats=ab)[0][0, last].float()

    print("question %r  answer token %d (%r)  base logit %.3f"
          % (q, ans, tok.decode([ans]).strip(), base))
    print("%6s | %-22s | %-26s" % ("n", "top-n by contribution", "random n (5 seeds mean)"))
    rng = np.random.default_rng(0)
    rows = []
    sizes = [1, 3, 10, 30, 100, 300, 1024]
    for n in sizes:
        sel = {li: ids_l[:n].tolist() for li, (ids_l, c) in per_layer.items()}
        lg2 = ablate(sel)
        drop = base - float(lg2[ans])
        top1 = int(lg2.argmax())
        ctl = []
        for _ in range(5):
            selc = {li: rng.choice(ids_l, size=min(n, len(ids_l)), replace=False).tolist()
                    for li, (ids_l, c) in per_layer.items()}
            lgc = ablate(selc)
            ctl.append(base - float(lgc[ans]))
        rows.append({"n": n, "drop_top": drop, "drop_ctl_mean": float(np.mean(ctl)),
                     "drop_ctl_sd": float(np.std(ctl)), "top1_after": top1,
                     "top1_changed": top1 != ans})
        print("%6d | drop %7.3f  top1 %-4d | mean %7.3f sd %6.3f"
              % (n, drop, top1, rows[-1]["drop_ctl_mean"], rows[-1]["drop_ctl_sd"]))
    return {"q": q, "answer_token": ans, "base_logit": base, "rows": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="lens/runs/roll-BIG-100M/best.pt")
    ap.add_argument("--size", default="100M")
    ap.add_argument("--q", default="What is 2 + 2?")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = BPETokenizer.load("data/chat/tokenizer.json")
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    m = GlassNetCtx(5656, a.size)
    m.load_state_dict(ck["state_dict"])
    m = m.to(dev).eval()
    print("ckpt", a.ckpt, "step", ck.get("step"), "device", dev)
    out = run(m, tok, a.q, dev)
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)
        print("saved", a.out)


if __name__ == "__main__":
    main()
