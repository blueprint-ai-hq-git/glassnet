#!/usr/bin/env python3
"""verify_names_level.py - 2026-12-31: verify each feature name UNDER ITS OWN READING LEVEL.

Why: verify_names_fresh.py measured every sampled name with one hook level (top-64). The merged
table now holds names measured at different levels (which = top8 / top16 / top64 / top2048). A
top-8 name is conditional on "the feature is among the 8 strongest of the token"; measuring it on
the top-64 firing set mixes in weak activations and reports 26.2 % survived although the same
names score 77 % on the held-out half under their own rule (diagnostic, not a refutation).

This script conditions per feature: for a feature named at top-N, its fresh-text share is
measured only at positions where it is inside the top-N of that token.  Hook captures top-64 per
token; top2048 names are skipped (cannot be derived from a top-64 capture) and reported as such.
CPU only. Output: lens/runs/NAMES-FRESH-VERIFY-LEVEL.json (+ table on stdout).
"""
import argparse
import json
import os
import random
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["GLASSNET_TOPK"] = "2048"
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bpe import BPETokenizer
from glassnet_ctx import GlassNetCtx
from verify_names_fresh import load_fresh_windows

V = 5656
LEVEL_K = {"top8": 8, "top16": 16, "top64": 64,
           "top8-prev": 8, "top8-next": 8}       # prev/next: same rank, token one step away
LEVEL_SHIFT = {"top8": 0, "top16": 0, "top64": 0, "top8-prev": -1, "top8-next": 1}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="lens/runs/roll-ANSCOVK2048-100M/best.pt")
    ap.add_argument("--names", default="lens/runs/CTX-FEATURE-NAMES-MERGED.json")
    ap.add_argument("--nwin", type=int, default=400)
    ap.add_argument("--win", type=int, default=128)
    ap.add_argument("--sample", type=int, default=300)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="lens/runs/NAMES-FRESH-VERIFY-LEVEL.json")
    a = ap.parse_args()

    tok = BPETokenizer.load("data/chat/tokenizer.json")
    names = json.load(open(a.names))
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    m = GlassNetCtx(V, "100M")
    m.load_state_dict(ck["state_dict"])
    m.eval()
    L = m.n_layers
    n_feat = m.blocks[0].ffn.n_feat
    print("[level] names source:", names.get("source"), "| ckpt step", ck.get("step"), flush=True)

    wins, win_srcs, win_groups, meta = load_fresh_windows(tok, a.nwin, a.win, a.seed)
    print("[level] windows %d x %d = %d tokens | no pool10M overlap"
          % (len(wins), a.win, meta["total_tokens"]), flush=True)

    # corpus base share
    cnt = np.zeros(V, dtype=np.int64)
    for w in wins:
        cnt += np.bincount(w, minlength=V)
    base = cnt.astype(np.float64) / cnt.sum()

    rng = random.Random(a.seed)
    sampled, ntok, level, claimed = {}, {}, {}, {}
    skip_top2048 = 0
    for li in range(L):
        rows = names["per_layer"][str(li)]
        skip_top2048 += sum(1 for r in rows if r.get("which") not in LEVEL_K)
        rows = [r for r in rows if r.get("which") in LEVEL_K]
        rng.shuffle(rows)
        rows = rows[:a.sample]
        sampled[li] = rows
        ntok[li] = np.asarray([int(r["token"]) for r in rows], dtype=np.int64)
        level[li] = [r.get("which") for r in rows]
        claimed[li] = np.asarray([float(r["p_token_given_feature"]) for r in rows],
                                 dtype=np.float64)
    print("[level] sampled %d per layer (seed %d); top2048-only names skipped: %d"
          % (a.sample, a.seed, skip_top2048), flush=True)

    # per (layer, level) lookup from feature id -> row index inside sampled[li]
    lut = {}
    for li in range(L):
        for lev in LEVEL_K:
            l = np.full(n_feat, -1, dtype=np.int32)
            for i, r in enumerate(sampled[li]):
                if level[li][i] == lev:
                    l[int(r["feature"])] = i
            lut[(li, lev)] = l

    fires = {li: np.zeros(len(sampled[li]), dtype=np.int64) for li in range(L)}
    hits = {li: np.zeros(len(sampled[li]), dtype=np.int64) for li in range(L)}

    caps = {}
    hooks = []
    for li, blk in enumerate(m.blocks):
        def make_hook(li):
            def hook(mod, inp, out):
                x = inp[0]
                with torch.no_grad():
                    pre = mod.W1(x)
                    _, ids = pre.topk(64, dim=-1)
                caps[li] = ids[0].detach().to("cpu").numpy().astype(np.int32)
            return hook
        hooks.append(blk.ffn.register_forward_hook(make_hook(li)))

    for wi, w in enumerate(wins):
        caps.clear()
        with torch.no_grad():
            m.forward_train(torch.tensor(w, device="cpu").long().unsqueeze(0))
        wt = np.asarray(w)
        for li in range(L):
            arr = caps[li]
            for lev, K in LEVEL_K.items():
                sh = LEVEL_SHIFT[lev]
                sub = lut[(li, lev)][arr[:, :K].reshape(-1)]
                if sh != 0:
                    if sh < 0:
                        sub[:K] = -1          # position 0 has no previous token
                    else:
                        sub[-K:] = -1         # last position has no next token
                sel = sub >= 0
                if not sel.any():
                    continue
                rs = sub[sel]
                T_w = arr.shape[0]
                if sh == 0:
                    tk0 = np.repeat(wt, K)
                elif sh < 0:
                    tk0 = np.repeat(np.concatenate(([wt[0]], wt[:T_w - 1])), K)
                else:
                    tk0 = np.repeat(np.concatenate((wt[1:T_w], [wt[T_w - 1]])), K)
                tk = tk0[sel]
                fires[li] += np.bincount(rs, minlength=len(sampled[li]))
                eq = tk == ntok[li][rs]
                hits[li] += np.bincount(rs[eq], minlength=len(sampled[li]))
        if (wi + 1) % 50 == 0:
            print("[level] window %d/%d" % (wi + 1, len(wins)), flush=True)
    for h in hooks:
        h.remove()

    out = {"names": a.names, "names_source": names.get("source"), "ckpt": a.ckpt,
           "windows": len(wins), "tokens": meta["total_tokens"], "sample": a.sample,
           "rule": "share_fresh >= 0.5 * p_token_given_feature at the feature's OWN level",
           "per_layer": {}, "by_level": {}, "per_feature": {}}
    all_surv = all_tot = 0
    all_chance = all_fired = 0
    per_level = {}
    for li in range(L):
        f, h = fires[li], hits[li]
        ok = f > 0
        share = np.zeros(len(f))
        share[ok] = h[ok] / f[ok]
        surv = ok & (share >= 0.5 * claimed[li])
        chance = ok & (share <= 1.5 * base[ntok[li]])
        out["per_layer"][str(li)] = {
            "sampled": int(len(f)), "fired": int(ok.sum()), "survived": int(surv.sum()),
            "survived_rate_of_fired": round(float(surv.sum() / max(1, ok.sum())), 4),
            "chance": int(chance.sum()),
            "median_share": round(float(np.median(share[ok])) if ok.any() else 0.0, 4),
            "median_claimed": round(float(np.median(claimed[li])), 4)}
        all_surv += int(surv.sum()); all_tot += int(ok.sum())
        all_chance += int(chance.sum()); all_fired += int(ok.sum())
        out["per_feature"][str(li)] = [
            {"feature": int(sampled[li][i]["feature"]), "which": level[li][i],
             "shift": int(sampled[li][i].get("shift", 0) or 0),
             "token": int(ntok[li][i]), "token_str": sampled[li][i].get("token_str"),
             "lift": sampled[li][i].get("lift"),
             "claimed": round(float(claimed[li][i]), 4),
             "fires": int(f[i]), "share": round(float(share[i]), 4),
             "survived": bool(surv[i]), "chance": bool(chance[i])}
            for i in range(len(f))]
        for lev in LEVEL_K:
            idx = np.asarray([i for i in range(len(f)) if level[li][i] == lev])
            if len(idx) == 0:
                continue
            d = per_level.setdefault(lev, {"sampled": 0, "fired": 0, "survived": 0, "chance": 0})
            d["sampled"] += int(len(idx))
            d["fired"] += int(ok[idx].sum())
            d["survived"] += int(surv[idx].sum())
            d["chance"] += int(chance[idx].sum())
        print("[level] L%d fired %d/%d survived %d (%.1f%%) chance %d median_share %.3f claimed %.3f"
              % (li, ok.sum(), len(f), surv.sum(), 100.0 * surv.sum() / max(1, ok.sum()),
                 chance.sum(), float(np.median(share[ok])) if ok.any() else 0.0,
                 float(np.median(claimed[li]))), flush=True)
    out["by_level"] = per_level
    out["overall"] = {"fired": all_fired, "survived": all_surv,
                      "survived_rate_of_fired": round(all_surv / max(1, all_fired), 4),
                      "chance": all_chance,
                      "chance_rate_of_fired": round(all_chance / max(1, all_fired), 4)}
    json.dump(out, open(a.out, "w"), indent=1)
    print("[level] OVERALL fired %d survived %d (%.1f%%) chance %d (%.1f%%) -> %s"
          % (all_fired, all_surv, 100.0 * all_surv / max(1, all_fired), all_chance,
             100.0 * all_chance / max(1, all_fired), a.out), flush=True)
    for lev, d in per_level.items():
        print("[level]   %s: fired %d survived %d (%.1f%%) chance %d"
              % (lev, d["fired"], d["survived"],
                 100.0 * d["survived"] / max(1, d["fired"]), d["chance"]), flush=True)


if __name__ == "__main__":
    main()
