#!/usr/bin/env python3
"""name_features_lift_big.py - STREAMING twin of name_features_lift.py (2026-12-31).

Why: name_features_lift.py keeps every window's top-k ids in RAM:
  8 layers x nwin x 128 x 2048 int32 -> 2000 windows = 16.8 GB -> the 256k-token naming pass
  was killed by the kernel (rc=137, log lens/runs/name-lift-big.log had only line 1).

This version never stores more than ONE window (8 x 1 MB) plus per-layer count matrices.  It does
two forward sweeps:
  pass 1: feature firing frequency on the NAME half  -> candidate features (fires >= minfires)
  pass 2: token counts for those candidates, name half and CHECK half (held-out stability)

Same definitions and same output row schema as name_features_lift.py, so the counts are
comparable to the old 5,165 / 5,003 (READMe) numbers:
  named   = in-table: the best token carries >= 10 % of the feature's firings (and >= max(5, 10 %))
  stable  = check_share (held-out half) >= half the in-sample p(token | feature fires)
  strong  = stable and lift >= 5

Usage: GLASSNET_TOPK=2048 python name_features_lift_big.py --ckpt ... --nwin 2000 --minfires 15
Outputs: --out (top-N per layer), --out_all (every named feature per layer), and a summary print.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bpe import BPETokenizer
from glassnet_ctx import GlassNetCtx

V = 5656


def load_rows(n_rows=400, srcs=("smol-magpie-ultra", "oasst2")):
    rows = []
    with open("data/pool10M/pool.jsonl", encoding="utf-8") as f:
        for line in f:
            o = json.loads(line)
            if o.get("src") in srcs:
                rows.append(o["text"])
                if len(rows) >= n_rows:
                    break
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="lens/runs/roll-ANSCOVK2048-100M/best.pt")
    ap.add_argument("--size", default="100M")
    ap.add_argument("--nwin", type=int, default=2000)
    ap.add_argument("--win", type=int, default=128)
    ap.add_argument("--minfires", type=int, default=15)
    ap.add_argument("--topn", type=int, default=40)
    ap.add_argument("--chunk", type=int, default=16)
    ap.add_argument("--pretop", type=int, default=0,
                    help="keep only the top-N features per token (0 = use the model's k)")
    ap.add_argument("--shift", type=int, default=0, choices=[-1, 0, 1],
                    help="name the feature by the token at position+shift (-1 prev, +1 next)")
    ap.add_argument("--tag", default="", help="suffix for the output file names")
    ap.add_argument("--srcs", default="smol-magpie-ultra,oasst2",
                    help="comma list of pool10M sources for the naming corpus")
    ap.add_argument("--nrows", type=int, default=400)
    ap.add_argument("--out", default="lens/runs/CTX-FEATURE-LIFT-BIG.json")
    ap.add_argument("--out_all", default="lens/runs/CTX-FEATURE-NAMES-BIG.json")
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = BPETokenizer.load("data/chat/tokenizer.json")
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    m = GlassNetCtx(V, a.size)
    m.load_state_dict(ck["state_dict"])
    m = m.to(dev).eval()
    L = m.n_layers
    n_feat = m.blocks[0].ffn.n_feat
    print("[bigx] dev=%s layers=%d n_feat=%d nwin=%d win=%d minfires=%d"
          % (dev, L, n_feat, a.nwin, a.win, a.minfires), flush=True)

    ids_all = []
    for r in load_rows(a.nrows, tuple(s.strip() for s in a.srcs.split(","))):
        ids_all += tok.encode(r, add_bos=False) + [2]
    ids_all = np.asarray(ids_all, dtype=np.int64)
    starts = np.linspace(0, len(ids_all) - a.win - 1, a.nwin).astype(int)
    wins = [ids_all[s:s + a.win] for s in starts]
    half = a.nwin // 2
    base = np.bincount(np.concatenate(wins), minlength=V).astype(np.float64)
    base = base / base.sum()

    caps = {}
    hooks = []
    for li, blk in enumerate(m.blocks):
        def make_hook(li):
            def hook(mod, inp, out):
                x = inp[0]
                with torch.no_grad():
                    pre = mod.W1(x)
                    kk = mod.k if not a.pretop else min(int(mod.k), int(a.pretop))
                    _, ids = pre.topk(kk, dim=-1)
                caps[li] = ids[0].detach().to("cpu").numpy().astype(np.int32)   # (T, k)
            return hook
        hooks.append(blk.ffn.register_forward_hook(make_hook(li)))

    def forward_window(w):
        caps.clear()
        with torch.no_grad():
            m.forward_train(torch.tensor(w, device=dev).long().unsqueeze(0))
        return dict(caps)

    t0 = time.time()
    # ---- pass 1: firing frequency on the name half -> candidates ----
    freq = {li: np.zeros(n_feat, dtype=np.int64) for li in range(L)}
    for i in range(half):
        c = forward_window(wins[i])
        for li in range(L):
            freq[li] += np.bincount(c[li].reshape(-1), minlength=n_feat)
        if (i + 1) % 250 == 0:
            print("[bigx] freq %d/%d  %.0fs" % (i + 1, half, time.time() - t0), flush=True)
    cand = {li: np.where(freq[li] >= a.minfires)[0] for li in range(L)}
    for li in range(L):
        print("[bigx] L%d candidates (>=%d firings, name half): %d of %d"
              % (li, a.minfires, len(cand[li]), n_feat), flush=True)
    lut = {}
    for li in range(L):
        l = np.full(n_feat, -1, dtype=np.int32)
        l[cand[li]] = np.arange(len(cand[li]), dtype=np.int32)
        lut[li] = l
    cnt = {li: np.zeros((len(cand[li]), V), dtype=np.int32) for li in range(L)}
    chk = {li: np.zeros((len(cand[li]), V), dtype=np.int32) for li in range(L)}

    def flush(buf, M):
        for li in range(L):
            if buf[li]:
                idx = np.concatenate(buf[li])
                n = len(cand[li])
                M[li] += np.bincount(idx, minlength=n * V).reshape(n, V).astype(np.int32)
                buf[li] = []

    for part, rng, M in (("name", range(0, half), cnt), ("check", range(half, a.nwin), chk)):
        buf = [[] for _ in range(L)]
        for j, i in enumerate(rng):
            c = forward_window(wins[i])
            w = wins[i]
            for li in range(L):
                arr = c[li]
                rows = lut[li][arr.reshape(-1)]
                if a.shift != 0:
                    kk = arr.shape[1]
                    if a.shift < 0:
                        rows[:kk] = -1          # position 0 has no previous token
                    else:
                        rows[-kk:] = -1         # last position has no next token
                sel = rows >= 0
                if sel.any():
                    tt = arr.shape[0]
                    kk = arr.shape[1]
                    if a.shift == 0:
                        toks = np.repeat(w[:tt], kk)
                    elif a.shift < 0:
                        toks = np.repeat(np.concatenate(([w[0]], w[:tt - 1])), kk)
                    else:
                        toks = np.repeat(np.concatenate((w[1:tt], [w[tt - 1]])), kk)
                    buf[li].append(rows[sel].astype(np.int64) * V + toks[sel])
            if (j + 1) % a.chunk == 0:
                flush(buf, M)
            if (j + 1) % 250 == 0:
                print("[bigx] %s counts %d  %.0fs" % (part, j + 1, time.time() - t0), flush=True)
        flush(buf, M)
    for h in hooks:
        h.remove()

    out = {"ckpt": a.ckpt, "step": ck.get("step"), "windows": a.nwin, "win": a.win,
           "minfires": a.minfires, "per_layer": {}}
    out_all = {}
    summ = {}
    for li in range(L):
        c_li = cand[li]
        tot = cnt[li].sum(1, keepdims=True).astype(np.float64) + 1e-9
        p = cnt[li] / tot
        lift = p / (base[None, :] + 1e-12)
        rows_out = []
        for i in range(len(c_li)):
            t_i = tot[i, 0]
            if t_i < a.minfires:
                continue
            good = cnt[li][i] >= max(5, 0.10 * t_i)
            if not good.any():
                continue
            j = int(np.argmax(np.where(good, lift[i], 0)))
            ct = int(chk[li][i].sum())
            cshare = float(chk[li][i][j] / ct) if ct else float("nan")
            rows_out.append({
                "feature": int(c_li[i]), "fires": int(cnt[li][i].sum()),
                "token": int(j), "token_str": tok.decode([j]).strip()[:24],
                "p_token_given_feature": round(float(p[i, j]), 4),
                "base_p": round(float(base[j]), 5),
                "lift": round(float(lift[i, j]), 2),
                "check_share": round(cshare, 4),
                "top3": [[int(t), tok.decode([int(t)]).strip()[:24], int(cnt[li][i][t])]
                         for t in np.argsort(-cnt[li][i])[:3]],
            })
        named = len(rows_out)
        stable = [r for r in rows_out if r["p_token_given_feature"] > 0.05
                  and r["check_share"] >= 0.5 * r["p_token_given_feature"]]
        strong = [r for r in stable if r["lift"] >= 5]
        rows_out.sort(key=lambda r: -r["lift"])
        out["per_layer"][str(li)] = rows_out[:a.topn]
        out_all[str(li)] = rows_out
        summ[str(li)] = {"candidates": int(len(c_li)), "named_in_table": named,
                         "stable": len(stable), "stable_lift5": len(strong)}
        print("[bigx] L%-2d cand %4d | named %4d | stable %4d | stable&lift5 %4d | e.g. %s"
              % (li, len(c_li), named, len(stable), len(strong),
                 ", ".join("%r#%d" % (r["token_str"], r["feature"]) for r in stable[:5])),
              flush=True)

    json.dump(out, open(a.out, "w"), indent=1)
    json.dump(out_all, open(a.out_all, "w"), indent=1)
    json.dump(summ, open(a.out.replace(".json", "-SUMMARY.json"), "w"), indent=1)
    tot_named = sum(v["named_in_table"] for v in summ.values())
    tot_stable = sum(v["stable"] for v in summ.values())
    tot_strong = sum(v["stable_lift5"] for v in summ.values())
    print("[bigx] TOTAL named %d | stable %d | stable&lift5 %d | of %d features"
          % (tot_named, tot_stable, tot_strong, L * n_feat), flush=True)
    print("[bigx] saved", a.out, a.out_all, flush=True)


if __name__ == "__main__":
    main()
