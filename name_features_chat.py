#!/usr/bin/env python3
"""name_features_chat.py - give the 100M chat model's GlassLayer features a NAME.

The chat model has 8 blocks; each block's FFN is a GlassLayer with n_feat=6144 features,
top-k=1024 active per token. They have ids, not names. This measures a name for each
feature from what actually fires it:

  for every active feature at every token position in a sample of chat text:
      count how often the feature fires, and which input token sits at that position
  name(feature) = its top token(s); a name is "honest" if that token covers most of
  the activations (precision measured on a HELD-OUT half of the windows).

Read-only (torch.no_grad, forward hooks only). Output: lens/runs/CTX-FEATURE-NAMES.json

Usage: python name_features_chat.py [--ckpt ...] [--nwin 160] [--win 256] [--top 100]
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


def load_rows(n_rows=300):
    """chat rows from the license-checked pool (same text the model trains on)."""
    rows = []
    with open("data/pool10M/pool.jsonl", encoding="utf-8") as f:
        for line in f:
            o = json.loads(line)
            if o.get("src") in ("smol-magpie-ultra", "oasst2"):
                rows.append(o["text"])
                if len(rows) >= n_rows:
                    break
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="lens/runs/roll-BIG2-100M/best.pt")
    ap.add_argument("--size", default="100M")
    ap.add_argument("--nwin", type=int, default=160)
    ap.add_argument("--win", type=int, default=256)
    ap.add_argument("--top", type=int, default=100, help="how many features per layer to name")
    ap.add_argument("--out", default="lens/runs/CTX-FEATURE-NAMES.json")
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = BPETokenizer.load("data/chat/tokenizer.json")
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    m = GlassNetCtx(V, a.size)
    m.load_state_dict(ck["state_dict"])
    m = m.to(dev).eval()
    print("ckpt %s | step %s | device %s" % (a.ckpt, ck.get("step"), dev))

    # windows
    rows = load_rows(400)
    ids_all = []
    for r in rows:
        ids_all += tok.encode(r, add_bos=False) + [2]
    ids_all = np.asarray(ids_all, dtype=np.int64)
    n_win = a.nwin
    starts = np.linspace(0, len(ids_all) - a.win - 1, n_win).astype(int)
    wins = [ids_all[s:s + a.win] for s in starts]
    half = n_win // 2
    print("sample: %d windows x %d tokens = %d tokens (name half %d, check half %d)"
          % (n_win, a.win, n_win * a.win, half, n_win - half))

    n_feat = m.blocks[0].ffn.n_feat
    k = m.blocks[0].ffn.k
    print("per layer: n_feat %d, top-k %d active per token" % (n_feat, k))

    caps = {}          # layer -> list of (ids (T,k), tokens (T,))
    hooks = []
    for li, blk in enumerate(m.blocks):
        caps[li] = []

        def make_hook(li, blk):
            def hook(mod, inp, out):
                x = inp[0]
                with torch.no_grad():
                    pre = mod.W1(x)
                    vals, ids = pre.topk(mod.k, dim=-1)
                caps[li].append(ids.detach().to("cpu").numpy().astype(np.int32))
            return hook
        hooks.append(blk.ffn.register_forward_hook(make_hook(li, blk)))

    with torch.no_grad():
        for w in wins:
            x = torch.tensor(w, device=dev).long().unsqueeze(0)
            caps_ = {}
            m.forward_train(x)
    for h in hooks:
        h.remove()

    # caps[li] is a list in the same order as windows (one tensor (1,T,k) each -> we stored numpy (1,T,k))
    res = {}
    for li in range(m.n_layers):
        arrs = [c[0] for c in caps[li]]         # list of (T,k)
        freq = np.zeros(n_feat, dtype=np.int64)
        for arr in arrs[:half]:
            freq += np.bincount(arr.reshape(-1), minlength=n_feat)
        topf = np.argsort(-freq)[:a.top]
        # token counts for the top features on the NAME half
        n_top = len(topf)
        idx_of = {int(f): i for i, f in enumerate(topf)}
        names = np.zeros((n_top, V), dtype=np.int32)
        for arr, w in zip(arrs[:half], wins[:half]):
            t = arr.shape[0]
            flat = arr.reshape(-1)
            toks = np.repeat(w[:t], arr.shape[1])
            sel = np.isin(flat, topf)
            if not sel.any():
                continue
            f_ids = flat[sel]
            t_ids = toks[sel]
            row = np.array([idx_of[int(f)] for f in f_ids])
            np.add.at(names, (row, t_ids), 1)
        # CHECK half: precision of the top token measured on windows the name never saw
        chk = np.zeros((n_top, V), dtype=np.int32)
        for arr, w in zip(arrs[half:], wins[half:]):
            t = arr.shape[0]
            flat = arr.reshape(-1)
            toks = np.repeat(w[:t], arr.shape[1])
            sel = np.isin(flat, topf)
            if not sel.any():
                continue
            f_ids = flat[sel]
            t_ids = toks[sel]
            row = np.array([idx_of[int(f)] for f in f_ids])
            np.add.at(chk, (row, t_ids), 1)

        layer_out = []
        for i, f in enumerate(topf):
            tot = int(names[i].sum())
            if tot == 0:
                continue
            order = np.argsort(-names[i])[:3]
            top_tok = int(order[0])
            share = float(names[i][top_tok]) / tot
            ctot = int(chk[i].sum())
            cshare = float(chk[i][top_tok]) / ctot if ctot else float("nan")
            layer_out.append({
                "feature": int(f), "activations_name": tot,
                "top_token": top_tok, "top_token_str": tok.decode([top_tok]).strip()[:24],
                "share": round(share, 3), "share_check": round(cshare, 3),
                "top3": [[int(t), tok.decode([int(t)]).strip()[:24], int(names[i][t])]
                         for t in order if names[i][t] > 0],
            })
        res[str(li)] = layer_out
        mean_share = float(np.mean([r["share"] for r in layer_out])) if layer_out else float("nan")
        print("L%d: %d features named (of %d), mean top-token share %.3f"
              % (li, len(layer_out), n_feat, mean_share))

    json.dump({"ckpt": a.ckpt, "step": ck.get("step"), "n_feat": n_feat, "k": k,
               "windows": n_win, "win": a.win, "per_layer": res},
              open(a.out, "w"), indent=1)
    print("saved", a.out)

    # print a short table for the reader
    print("\n=== L0 top 15 features by firing count ===")
    for r in res["0"][:15]:
        print("  #%-5d fires %7d | top token %-10r share %.2f (check %.2f) | top3 %s"
              % (r["feature"], r["activations_name"], r["top_token_str"], r["share"],
                 r["share_check"], [(t[1], t[2]) for t in r["top3"]]))
    print("\n=== L7 top 15 ===")
    for r in res[str(m.n_layers - 1)][:15]:
        print("  #%-5d fires %7d | top token %-10r share %.2f (check %.2f) | top3 %s"
              % (r["feature"], r["activations_name"], r["top_token_str"], r["share"],
                 r["share_check"], [(t[1], t[2]) for t in r["top3"]]))


if __name__ == "__main__":
    main()
