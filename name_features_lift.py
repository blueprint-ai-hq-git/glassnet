#!/usr/bin/env python3
"""name_features_lift.py - feature NAMES by LIFT (not by raw share).

Why: name_features_chat.py named features by the most frequent token at positions where
they fire. Every top feature fires at (almost) EVERY position (top-k = 1024 of 6144 active
per token), so its top token is just the most frequent token in English ('the', share 0.04)
- the name says nothing. Lift fixes that:

    lift(feature, token) = P(token | feature fires) / P(token in corpus)

A feature that fires twice as often on digits as on average has lift 2 on digits.

Outputs a table of the strongest NAMED features (lift high, enough firings), with the
check-half precision. Read-only. Usage:
  python name_features_lift.py [--ckpt ...] [--nwin 80] [--win 128] [--minfires 30] [--topn 25]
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
    ap.add_argument("--topn", type=int, default=25)
    ap.add_argument("--out", default="lens/runs/CTX-FEATURE-LIFT.json")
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

    # corpus token frequency (same windows)
    base = np.bincount(np.concatenate(wins), minlength=V).astype(np.float64)
    base = base / base.sum()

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
    out = {"ckpt": a.ckpt, "step": ck.get("step"), "windows": a.nwin, "win": a.win, "per_layer": {}}

    for li in range(m.n_layers):
        arrs = [c[0] for c in caps[li]]
        # count matrix for the name half, only for features that fire >= minfires times
        freq = np.zeros(n_feat, dtype=np.int64)
        for arr in arrs[:half]:
            freq += np.bincount(arr.reshape(-1), minlength=n_feat)
        cand = np.where(freq >= a.minfires)[0]
        print("L%d: %d features with >= %d firings (of %d)" % (li, len(cand), a.minfires, n_feat))
        # per feature counts on name half and check half
        idx = {int(f): i for i, f in enumerate(cand)}
        cnt = np.zeros((len(cand), V), dtype=np.int32)
        chk = np.zeros((len(cand), V), dtype=np.int32)
        for part, arrs_p, wins_p in (("name", arrs[:half], wins[:half]),
                                     ("check", arrs[half:], wins[half:])):
            M = cnt if part == "name" else chk
            for arr, w in zip(arrs_p, wins_p):
                t = arr.shape[0]
                flat = arr.reshape(-1)
                toks = np.repeat(w[:t], arr.shape[1])
                sel = np.isin(flat, cand)
                if not sel.any():
                    continue
                rows = np.array([idx[int(f)] for f in flat[sel]])
                np.add.at(M, (rows, toks[sel]), 1)
        # lift per (feature, token)
        tot = cnt.sum(1, keepdims=True).astype(np.float64) + 1e-9
        p_tok_given_f = cnt / tot
        lift = p_tok_given_f / (base[None, :] + 1e-12)
        # report: per feature, the token with the highest lift that has at least 10% of the firings
        rows_out = []
        for i, f in enumerate(cand):
            if tot[i, 0] < a.minfires:
                continue
            c = cnt[i]
            good = c >= max(5, 0.10 * tot[i, 0])
            if good.sum() == 0:
                continue
            j = int(np.argmax(np.where(good, lift[i], 0)))
            ctot = int(chk[i].sum())
            cshare = float(chk[i][j] / ctot) if ctot else float("nan")
            rows_out.append({
                "feature": int(f), "fires": int(cnt[i].sum()),
                "token": int(j), "token_str": tok.decode([j]).strip()[:24],
                "p_token_given_feature": round(float(p_tok_given_f[i, j]), 4),
                "base_p": round(float(base[j]), 5),
                "lift": round(float(lift[i, j]), 2),
                "check_share": round(cshare, 4),
                "top3": [[int(t), tok.decode([int(t)]).strip()[:24], int(c[t])]
                         for t in np.argsort(-c)[:3]],
            })
        rows_out.sort(key=lambda r: -r["lift"])
        out["per_layer"][str(li)] = rows_out[:a.topn]
        if rows_out:
            print("  best lifts: " + "; ".join(
                "#%d→%r x%.1f" % (r["feature"], r["token_str"], r["lift"]) for r in rows_out[:5]))

    json.dump(out, open(a.out, "w"), indent=1)
    print("saved", a.out)
    print("\n=== layer 0 top %d by lift ===" % a.topn)
    for r in out["per_layer"]["0"]:
        print("  #%-5d fires %6d | token %-12r p=%.3f base=%.4f lift %5.1f | check %.3f | top3 %s"
              % (r["feature"], r["fires"], r["token_str"], r["p_token_given_feature"],
                 r["base_p"], r["lift"], r["check_share"],
                 [(t[1], t[2]) for t in r["top3"]]))


if __name__ == "__main__":
    main()
