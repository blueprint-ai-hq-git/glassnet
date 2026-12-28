#!/usr/bin/env python3
"""name_features_direction.py - a name for EVERY GlassLayer feature, from the weights.

Why: the empirical naming (name_features_lift.py) only names a feature when ONE token
carries >= 10% of its firings -> 1,055 of 6,144 in L0 and 227 of 6,144 in L7. The other
~85% are "unnamed". This names all of them from the two weight matrices themselves:

  READ  direction  = row f of W1 (d-dim): which token embeddings line up with it most
                     -> "fires when the token it reads is ..."
  WRITE direction  = column f of W2 (d-dim): which token embeddings it pushes up most
                     -> "pushes towards ..."

Both are cosine (direction only, magnitude ignored). This is a HYPOTHESIS about the feature,
so it is checked against the only independent evidence we have: the empirical lift table on
held-out windows. If READ and empirical names agree far above chance (10/5656 = 0.18%), the
weight-direction name is a real name, not decoration.

Output: lens/runs/CTX-FEATURE-DIR.json  (per layer: for each feature, top-5 read + write tokens)
        lens/runs/CTX-FEATURE-DIR-AGREEMENT.json (how often it agrees with the lift names)
Read-only, torch.no_grad. Usage: python name_features_direction.py [--ckpt ...] [--topn 5]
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

V = 5656


def topk_strings(tok, ids_row, scores_row, k=5):
    return [[int(i), tok.decode([int(i)]).strip()[:24], round(float(s), 3)]
            for i, s in zip(ids_row[:k], scores_row[:k])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="lens/runs/roll-BIG2-100M/best.pt")
    ap.add_argument("--size", default="100M")
    ap.add_argument("--topn", type=int, default=5)
    ap.add_argument("--out", default="lens/runs/CTX-FEATURE-DIR.json")
    ap.add_argument("--agree", default="lens/runs/CTX-FEATURE-DIR-AGREEMENT.json")
    ap.add_argument("--lift", default="lens/runs/CTX-FEATURE-LIFT.json")
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = BPETokenizer.load("data/chat/tokenizer.json")
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    m = GlassNetCtx(V, a.size)
    m.load_state_dict(ck["state_dict"])
    m = m.to(dev).eval()
    print("ckpt %s | step %s | best_val %s | device %s"
          % (a.ckpt, ck.get("step"), ck.get("best_val"), dev))

    with torch.no_grad():
        emb = m.emb.weight.detach().float()                      # (V, d) tied with head
        en = emb / (emb.norm(dim=1, keepdim=True) + 1e-9)         # (V, d) unit rows

    out = {"ckpt": a.ckpt, "step": ck.get("step"), "topn": a.topn, "per_layer": {}}

    for li, blk in enumerate(m.blocks):
        ffn = blk.ffn
        with torch.no_grad():
            W1 = ffn.W1.weight.detach().float()                  # (F, d)
            W2 = ffn.W2.weight.detach().float()                  # (d, F)
            w1n = W1 / (W1.norm(dim=1, keepdim=True) + 1e-9)     # (F, d)
            w2n = W2.T / (W2.T.norm(dim=1, keepdim=True) + 1e-9)  # (F, d)
            reads = w1n @ en.T                                   # (F, V) cosine
            writes = w2n @ en.T                                  # (F, V)
            rv, ri = reads.topk(a.topn, dim=-1)
            wv, wi = writes.topk(a.topn, dim=-1)
        rv, ri = rv.cpu().numpy(), ri.cpu().numpy()
        wv, wi = wv.cpu().numpy(), wi.cpu().numpy()
        layer = []
        for f in range(W1.shape[0]):
            layer.append({"f": f,
                          "read": topk_strings(tok, ri[f], rv[f], a.topn),
                          "write": topk_strings(tok, wi[f], wv[f], a.topn)})
        out["per_layer"][str(li)] = layer
        print("L%d: named %d features | example read %r write %r"
              % (li, len(layer),
                 [t[1] for t in layer[0]["read"][:3]], [t[1] for t in layer[0]["write"][:3]]))
        del reads, writes
        if dev == "cuda":
            torch.cuda.empty_cache()

    json.dump(out, open(a.out, "w"))
    print("saved", a.out, "%.1f MB" % (os.path.getsize(a.out) / 2 ** 20))

    # ---- agreement check against the independent empirical (lift) names
    try:
        L = json.load(open(a.lift))
    except Exception as e:
        print("no lift table (%r) -> agreement check skipped" % (e,))
        return
    ag = {"chance_top10": 10.0 / V, "layers": {}}
    for li in range(m.n_layers):
        rows = L["per_layer"].get(str(li), [])
        layer = out["per_layer"][str(li)]
        stable = [r for r in rows if r["p_token_given_feature"] > 0.05
                  and r["check_share"] >= 0.5 * r["p_token_given_feature"]]
        hit10_r = hit10_w = 0
        n = 0
        for r in stable:
            f = int(r["feature"])
            t = int(r["token"])
            if f >= len(layer):
                continue
            n += 1
            rd = [x[0] for x in layer[f]["read"]]
            wr = [x[0] for x in layer[f]["write"]]
            hit10_r += (t in rd)
            hit10_w += (t in wr)
        ag["layers"][str(li)] = {"stable_lift_names": n,
                                 "read_top5_agrees": hit10_r, "write_top5_agrees": hit10_w,
                                 "read_frac": round(hit10_r / max(1, n), 4),
                                 "write_frac": round(hit10_w / max(1, n), 4)}
        print("L%d: %d stable lift names | READ top-5 agrees %d (%.1f%%, chance %.2f%%) | "
              "WRITE top-5 agrees %d (%.1f%%)"
              % (li, n, hit10_r, 100 * hit10_r / max(1, n), 100 * 5 / V,
                 hit10_w, 100 * hit10_w / max(1, n)))
    json.dump(ag, open(a.agree, "w"), indent=1)
    print("saved", a.agree)


if __name__ == "__main__":
    main()
