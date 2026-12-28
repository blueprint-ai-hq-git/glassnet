#!/usr/bin/env python3
"""name_features_context.py - names for GlassLayer features that read CONTEXT, not the token.

name_features_lift.py named 1,055 of 6,144 features in L0 (227 in L7) by the token sitting at
the firing position. The rest fire on nearly every token -> no single-token name. This asks
whether the feature is named by the token BEFORE it or AFTER it instead:

   for every firing of feature f at position t: record  w[t-1], w[t], w[t+1]
   for each of the three columns: lift = P(token at that offset | f fires) / P(token)
   take the best (highest lift, token carries >= 10 % of firings) of the three
   re-measure that token's share on a HELD-OUT half of the windows (stability check)

Output: lens/runs/CTX-FEATURE-CONTEXT.json
Usage: python name_features_context.py [--ckpt ...] [--nwin 80] [--win 128]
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


def load_rows(n_rows=400):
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
    ap.add_argument("--nwin", type=int, default=80)
    ap.add_argument("--win", type=int, default=128)
    ap.add_argument("--minfires", type=int, default=30)
    ap.add_argument("--out", default="lens/runs/CTX-FEATURE-CONTEXT.json")
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = BPETokenizer.load("data/chat/tokenizer.json")
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    m = GlassNetCtx(V, a.size)
    m.load_state_dict(ck["state_dict"])
    m = m.to(dev).eval()

    ids_all = []
    for r in load_rows(400):
        ids_all += tok.encode(r, add_bos=False) + [2]
    ids_all = np.asarray(ids_all, dtype=np.int64)
    starts = np.linspace(0, len(ids_all) - a.win - 1, a.nwin).astype(int)
    wins = [ids_all[s:s + a.win] for s in starts]
    half = a.nwin // 2

    # corpus token frequencies per offset (prev / cur / next)
    def freqs(ws):
        cnt = np.zeros((3, V), dtype=np.float64)
        for w in ws:
            cnt[0] += np.bincount(w[:-1], minlength=V)   # prev of t = w[t-1]
            cnt[1] += np.bincount(w, minlength=V)
            cnt[2] += np.bincount(w[1:], minlength=V)    # next of t = w[t+1]
        return cnt / cnt.sum(1, keepdims=True)

    base = freqs(wins)

    caps = {li: [] for li in range(m.n_layers)}
    hooks = []
    for li, blk in enumerate(m.blocks):
        def make_hook(li):
            def hook(mod, inp, out):
                x = inp[0]
                with torch.no_grad():
                    pre = mod.W1(x)
                    _, ids = pre.topk(mod.k, dim=-1)
                caps[li].append(ids.detach().to("cpu").numpy().astype(np.int32))
            return hook
        hooks.append(blk.ffn.register_forward_hook(make_hook(li)))
    with torch.no_grad():
        for w in wins:
            m.forward_train(torch.tensor(w, device=dev).long().unsqueeze(0))
    for h in hooks:
        h.remove()

    n_feat = m.blocks[0].ffn.n_feat
    out = {"ckpt": a.ckpt, "step": ck.get("step"), "nwin": a.nwin, "win": a.win, "per_layer": {}}

    for li in range(m.n_layers):
        arrs = [c[0] for c in caps[li]]
        freq = np.zeros(n_feat, dtype=np.int64)
        for arr in arrs[:half]:
            freq += np.bincount(arr.reshape(-1), minlength=n_feat)
        cand = np.where(freq >= a.minfires)[0]
        idx = {int(f): i for i, f in enumerate(cand)}
        n_c = len(cand)
        # counts (n_cand, 3, V) for name half, (n_cand, V) per offset for check half
        cnt = np.zeros((n_c, 3, V), dtype=np.float32)
        chk = np.zeros((n_c, 3, V), dtype=np.float32)
        for part, arrs_p, ws, M in (("name", arrs[:half], wins[:half], cnt),
                                    ("check", arrs[half:], wins[half:], chk)):
            for arr, w in zip(arrs_p, ws):
                t = arr.shape[0]
                flat = arr.reshape(-1)
                sel = np.isin(flat, cand)
                if not sel.any():
                    continue
                rows = np.array([idx[int(f)] for f in flat[sel]])
                # offsets: prev w[t'-1] (clip 0), cur w[t'], next w[t'+1] (clip last)
                tt = np.repeat(np.arange(t), arr.shape[1])[sel]
                wv = np.asarray(w)
                prev = wv[np.clip(tt - 1, 0, t - 1)]
                nxt = wv[np.clip(tt + 1, 0, t - 1)]
                cur = wv[tt]
                for oi, toks in enumerate((prev, cur, nxt)):
                    np.add.at(M, (rows, oi, toks), 1)

        tot = cnt.sum(2, keepdims=True) + 1e-9                     # (n_c,3,1)
        lift = (cnt / tot) / (base[None, :, :] + 1e-12)             # (n_c,3,V)
        # choose the best offset+token for each feature: token covers >=10% of its firings
        names = []
        for ii in range(n_c):
            best = None
            for oi in range(3):
                c = cnt[ii, oi]
                good = c >= max(5, 0.10 * tot[ii, oi, 0])
                if not good.any():
                    continue
                j = int(np.argmax(np.where(good, lift[ii, oi], 0)))
                if best is None or lift[ii, oi, j] > best[2]:
                    best = (oi, j, float(lift[ii, oi, j]), float(c[j] / tot[ii, oi, 0]),
                            float(chk[ii, oi].sum() and chk[ii, oi, j] / chk[ii, oi].sum() or 0.0))
            if best is None:
                continue
            oi, j, lf, sh, cs = best
            names.append({"feature": int(cand[ii]), "offset": ("prev", "cur", "next")[oi],
                          "token": j, "token_str": tok.decode([int(j)]).strip()[:24],
                          "share": round(sh, 3), "lift": round(lf, 2),
                          "check_share": round(cs, 3),
                          "stable": bool(cs >= 0.5 * sh),
                          "stable_lift5": bool(cs >= 0.5 * sh and lf >= 5)})
        out["per_layer"][str(li)] = names
        ns = sum(1 for r in names if r["stable"])
        ns5 = sum(1 for r in names if r["stable_lift5"])
        print("L%d: %d/%d features named (best of prev/cur/next), stable %d, stable & lift>=5 %d"
              % (li, len(names), n_feat, ns, ns5))
        del cnt, chk, lift

    n_named = sum(len(v) for v in out["per_layer"].values())
    n_stable = sum(1 for v in out["per_layer"].values() for r in v if r["stable"])
    n_s5 = sum(1 for v in out["per_layer"].values() for r in v if r["stable_lift5"])
    out["summary"] = {"named": n_named, "stable": n_stable, "stable_lift5": n_s5,
                      "of": n_feat * m.n_layers}
    json.dump(out, open(a.out, "w"), indent=1)
    print("saved %s | TOTAL named %d of %d, stable %d, stable & lift>=5 %d"
          % (a.out, n_named, n_feat * m.n_layers, n_stable, n_s5))


if __name__ == "__main__":
    main()
