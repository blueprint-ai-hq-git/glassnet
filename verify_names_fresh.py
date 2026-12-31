#!/usr/bin/env python3
"""verify_names_fresh.py - Independent CPU verification of CTX-FEATURE-NAMES-MERGED.json
on FRESH chat text disjoint from data/pool10M/pool.jsonl.

Hard rules honored:
  - Always runs on CPU (respects CUDA_VISIBLE_DEVICES="").
  - Sets GLASSNET_TOPK=2048 BEFORE importing glassnet_ctx.
  - Read-only access to datasets, checkpoint, and name table.

Outputs:
  - Prints corpus counts, compact per-layer + overall verification table, and diagnostics.
  - Writes lens/runs/NAMES-FRESH-VERIFY.json (configurable via --out).
"""
import argparse
import json
import math
import os
import random
import sys
import time
from collections import Counter, defaultdict

# Must be set BEFORE importing glassnet_ctx so the model uses k=2048.
os.environ["GLASSNET_TOPK"] = "2048"

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bpe import BPETokenizer
from glassnet_ctx import GlassNetCtx

V = 5656
CHAT_SRCS = (
    "smol-magpie-ultra",
    "oasst2",
    "slimorca",
    "ultrachat",
    "openorca",
    "hh-rlhf",
    "short-direct",
)


def load_fresh_windows(tok, nwin=400, win=128, seed=42, eos_id=2):
    """Build non-overlapping win-token windows from valBIG + poolBIG rows NOT in pool10M."""
    p10_texts = set()
    p10_rows = 0
    with open("data/pool10M/pool.jsonl", encoding="utf-8") as f:
        for line in f:
            p10_rows += 1
            o = json.loads(line)
            p10_texts.add(o["text"])

    fresh_by_src = defaultdict(list)
    file_stats = {}
    for path in ("data/valBIG/val.jsonl", "data/poolBIG/pool.jsonl"):
        total = 0
        excluded_overlap = 0
        kept_chat = 0
        with open(path, encoding="utf-8") as f:
            for line in f:
                total += 1
                o = json.loads(line)
                txt = o.get("text", "")
                if txt in p10_texts:
                    excluded_overlap += 1
                    continue
                src = o.get("src")
                if src in CHAT_SRCS:
                    fresh_by_src[src].append(txt)
                    kept_chat += 1
        file_stats[path] = {
            "total_rows": total,
            "excluded_in_pool10M": excluded_overlap,
            "fresh_chat_rows": kept_chat,
        }

    # Verify zero exact-text overlap in kept rows.
    for src, texts in fresh_by_src.items():
        for t in texts:
            if t in p10_texts:
                raise RuntimeError(f"Overlap detected for src={src}")

    rng = random.Random(seed)
    avail_srcs = sorted(fresh_by_src.keys())
    for s in avail_srcs:
        rng.shuffle(fresh_by_src[s])

    # Allocate balanced targets: half from fresh oasst2 (if available), half evenly from other chat srcs.
    targets = {}
    if "oasst2" in fresh_by_src:
        other_srcs = [s for s in avail_srcs if s != "oasst2"]
        oasst_target = nwin // 2
        rem = nwin - oasst_target
        targets["oasst2"] = oasst_target
        if other_srcs:
            q, r = divmod(rem, len(other_srcs))
            for i, s in enumerate(other_srcs):
                targets[s] = q + (1 if i < r else 0)
    else:
        q, r = divmod(nwin, len(avail_srcs))
        for i, s in enumerate(avail_srcs):
            targets[s] = q + (1 if i < r else 0)

    wins = []
    win_srcs = []
    win_groups = []
    used_rows = Counter()
    used_wins = Counter()
    leftover_needed = 0

    def encode_windows_for_src(src, target_n):
        toks = []
        rows_used = 0
        out_w = []
        need_toks = target_n * win
        for txt in fresh_by_src[src]:
            if len(toks) >= need_toks:
                break
            toks.extend(tok.encode(txt, add_bos=False))
            toks.append(eos_id)
            rows_used += 1
        n_possible = len(toks) // win
        n_take = min(target_n, n_possible)
        for i in range(n_take):
            out_w.append(np.asarray(toks[i * win:(i + 1) * win], dtype=np.int64))
        return out_w, rows_used

    for s in avail_srcs:
        w_s, r_u = encode_windows_for_src(s, targets[s])
        used_rows[s] = r_u
        used_wins[s] = len(w_s)
        for w in w_s:
            wins.append(w)
            win_srcs.append(s)
            win_groups.append("fresh_oasst2" if s == "oasst2" else "other_fresh_chat")
        if len(w_s) < targets[s]:
            leftover_needed += targets[s] - len(w_s)

    if len(wins) < nwin:
        raise RuntimeError(f"Only built {len(wins)} windows, requested {nwin}")

    # Deterministic check: no duplicate windows across corpus.
    win_hashes = {w.tobytes() for w in wins}
    meta = {
        "pool10M_rows": p10_rows,
        "pool10M_unique_texts": len(p10_texts),
        "file_stats": file_stats,
        "available_fresh_chat_rows": {s: len(fresh_by_src[s]) for s in avail_srcs},
        "windows_per_src": dict(used_wins),
        "rows_encoded_per_src": dict(used_rows),
        "total_windows": len(wins),
        "unique_windows": len(win_hashes),
        "win_len": win,
        "total_tokens": len(wins) * win,
    }
    return wins, win_srcs, win_groups, meta


def median_or_none(vals):
    if not vals:
        return None
    return float(np.median(np.asarray(vals, dtype=np.float64)))


def summarize_records(recs):
    n = len(recs)
    fired = [r for r in recs if r["fires_fresh"] > 0]
    fired5 = [r for r in recs if r["fires_fresh"] >= 5]
    zero = n - len(fired)

    surv_p = [r for r in fired if r["survived_vs_p"]]
    surv_c = [r for r in fired if r["survived_vs_check"] is True]
    has_check_fired = [r for r in fired if r["survived_vs_check"] is not None]
    chance = [r for r in fired if r["is_chance"]]
    surv_p_f5 = [r for r in fired5 if r["survived_vs_p"]]
    chance_f5 = [r for r in fired5 if r["is_chance"]]

    lifts_fresh = [r["lift_fresh"] for r in fired if r["lift_fresh"] is not None and math.isfinite(r["lift_fresh"])]
    lifts_claimed = [r["claimed_lift"] for r in recs if r["claimed_lift"] is not None]
    med_meas = median_or_none([r["share_fresh"] for r in fired])
    med_claim_all = median_or_none([r["claimed_p"] for r in recs])
    med_claim_fired = median_or_none([r["claimed_p"] for r in fired])
    med_check_all = median_or_none([r["check_share"] for r in recs if r["check_share"] is not None and math.isfinite(r["check_share"])])
    med_lift_fresh = median_or_none(lifts_fresh)
    med_lift_claimed = median_or_none(lifts_claimed)

    return {
        "sampled": n,
        "fired": len(fired),
        "zero_fires": zero,
        "survived": len(surv_p),
        "survived_rate_of_sampled": round(len(surv_p) / n, 4) if n else None,
        "survived_rate_of_fired": round(len(surv_p) / len(fired), 4) if fired else None,
        "survived_vs_check": len(surv_c),
        "survived_vs_check_denom": len(has_check_fired),
        "survived_vs_check_rate_of_fired": round(len(surv_c) / len(has_check_fired), 4) if has_check_fired else None,
        "median_measured_share": round(med_meas, 4) if med_meas is not None else None,
        "median_claimed_share": round(med_claim_all, 4) if med_claim_all is not None else None,
        "median_claimed_share_fired": round(med_claim_fired, 4) if med_claim_fired is not None else None,
        "median_check_share": round(med_check_all, 4) if med_check_all is not None else None,
        "chance": len(chance),
        "chance_rate_of_fired": round(len(chance) / len(fired), 4) if fired else None,
        "chance_rate_of_sampled": round(len(chance) / n, 4) if n else None,
        "median_fresh_lift": round(med_lift_fresh, 2) if med_lift_fresh is not None else None,
        "median_claimed_lift": round(med_lift_claimed, 2) if med_lift_claimed is not None else None,
        "median_fires_fresh": round(float(np.median([r["fires_fresh"] for r in recs])), 1) if recs else None,
        "fires_ge5": len(fired5),
        "survived_fires_ge5_rate": round(len(surv_p_f5) / len(fired5), 4) if fired5 else None,
        "chance_fires_ge5_rate": round(len(chance_f5) / len(fired5), 4) if fired5 else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="lens/runs/roll-ANSCOVK2048-100M/best.pt")
    ap.add_argument("--size", default="100M")
    ap.add_argument("--names", default="lens/runs/CTX-FEATURE-NAMES-MERGED.json")
    ap.add_argument("--tok", default="data/chat/tokenizer.json")
    ap.add_argument("--nwin", type=int, default=400)
    ap.add_argument("--win", type=int, default=128)
    ap.add_argument("--sample", type=int, default=300)
    ap.add_argument("--pretop", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="lens/runs/NAMES-FRESH-VERIFY.json")
    a = ap.parse_args()

    t0 = time.time()
    dev = "cpu"
    print(f"[verify] device={dev} GLASSNET_TOPK={os.environ.get('GLASSNET_TOPK')} "
          f"nwin={a.nwin} win={a.win} sample={a.sample}/layer pretop={a.pretop} seed={a.seed}",
          flush=True)

    tok = BPETokenizer.load(a.tok)
    names_doc = json.load(open(a.names, encoding="utf-8"))
    per_layer_names = names_doc["per_layer"]
    print(f"[verify] loaded names: {a.names} | source={names_doc.get('source')!r}", flush=True)

    wins, win_srcs, win_groups, corpus_meta = load_fresh_windows(
        tok, nwin=a.nwin, win=a.win, seed=a.seed
    )
    print(f"[verify] pool10M rows={corpus_meta['pool10M_rows']} "
          f"(unique texts={corpus_meta['pool10M_unique_texts']})", flush=True)
    for path, st in corpus_meta["file_stats"].items():
        print(f"[verify] {path}: total={st['total_rows']} "
              f"excluded_in_pool10M={st['excluded_in_pool10M']} "
              f"fresh_chat_rows={st['fresh_chat_rows']}", flush=True)
    print(f"[verify] FRESH corpus: {corpus_meta['total_windows']} windows x {corpus_meta['win_len']} "
          f"= {corpus_meta['total_tokens']} tokens | unique_windows={corpus_meta['unique_windows']}",
          flush=True)
    print(f"[verify] windows_per_src={corpus_meta['windows_per_src']}", flush=True)

    # Load model onto CPU
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    m = GlassNetCtx(V, a.size)
    m.load_state_dict(ck["state_dict"])
    m = m.to(dev).eval()
    L = m.n_layers
    n_feat = m.blocks[0].ffn.n_feat
    print(f"[verify] loaded ckpt {a.ckpt} (step={ck.get('step')}, best_val={ck.get('best_val')}) "
          f"layers={L} n_feat={n_feat} k={m.blocks[0].ffn.k}", flush=True)

    # Random sample of `a.sample` named features per layer (fixed seed)
    rng_feat = random.Random(a.seed)
    sampled = {}
    lut = {}
    target_tok = {}
    for li in range(L):
        rows = list(per_layer_names[str(li)])
        rows.sort(key=lambda r: int(r["feature"]))
        k_pick = min(a.sample, len(rows))
        picked = rng_feat.sample(rows, k_pick)
        sampled[li] = picked
        l_arr = np.full(n_feat, -1, dtype=np.int32)
        t_arr = np.zeros(k_pick, dtype=np.int64)
        for idx, r in enumerate(picked):
            l_arr[int(r["feature"])] = idx
            t_arr[idx] = int(r["token"])
        lut[li] = l_arr
        target_tok[li] = t_arr
    which_counts = Counter(r.get("which") for li in range(L) for r in sampled[li])
    print(f"[verify] sampled {sum(len(sampled[li]) for li in range(L))} features "
          f"({a.sample}/layer) | which={dict(which_counts)}", flush=True)

    # Count base token frequencies in all / fresh_oasst2 / other_fresh_chat
    groups = ("all", "fresh_oasst2", "other_fresh_chat")
    tok_counts = {g: np.zeros(V, dtype=np.int64) for g in groups}
    for w, g in zip(wins, win_groups):
        bc = np.bincount(w, minlength=V)
        tok_counts["all"] += bc
        tok_counts[g] += bc
    base_share = {}
    for g in groups:
        tot_g = tok_counts[g].sum()
        base_share[g] = tok_counts[g].astype(np.float64) / tot_g if tot_g > 0 else np.zeros(V)

    # Counters: group -> layer -> array of length len(sampled[li])
    fires = {g: {li: np.zeros(len(sampled[li]), dtype=np.int64) for li in range(L)} for g in groups}
    hits = {g: {li: np.zeros(len(sampled[li]), dtype=np.int64) for li in range(L)} for g in groups}

    # Also track rank-specific active counts for diagnostic (top-16 / top-64) — zero extra forward pass
    caps = {}
    hooks = []
    for li, blk in enumerate(m.blocks):
        def make_hook(li):
            def hook(mod, inp, out):
                x = inp[0]
                with torch.no_grad():
                    pre = mod.W1(x)
                    kk = min(int(mod.k), int(a.pretop))
                    _, ids = pre.topk(kk, dim=-1)
                caps[li] = ids[0].detach().to("cpu").numpy().astype(np.int32)  # (T, kk)
            return hook
        hooks.append(blk.ffn.register_forward_hook(make_hook(li)))

    t_fwd = time.time()
    for i, (w, g) in enumerate(zip(wins, win_groups)):
        caps.clear()
        with torch.no_grad():
            m.forward_train(torch.tensor(w, device=dev).long().unsqueeze(0))
        for li in range(L):
            arr = caps[li]  # (T, kk)
            r_idx = lut[li][arr.reshape(-1)]
            sel = r_idx >= 0
            if not sel.any():
                continue
            rs = r_idx[sel]
            toks = np.repeat(w[:arr.shape[0]], arr.shape[1])[sel]
            f_inc = np.bincount(rs, minlength=len(sampled[li]))
            hit_mask = toks == target_tok[li][rs]
            h_inc = np.bincount(rs[hit_mask], minlength=len(sampled[li])) if hit_mask.any() else 0
            fires["all"][li] += f_inc
            hits["all"][li] += h_inc
            fires[g][li] += f_inc
            hits[g][li] += h_inc
        if (i + 1) % 50 == 0 or (i + 1) == len(wins):
            el = time.time() - t_fwd
            print(f"[verify] forward {i + 1}/{len(wins)} windows | {el:.1f}s ({el / (i + 1):.3f}s/win)",
                  flush=True)

    for h in hooks:
        h.remove()

    # Build per-feature records per group
    def build_records(group):
        by_layer = {}
        for li in range(L):
            recs = []
            bs = base_share[group]
            for idx, r in enumerate(sampled[li]):
                f_n = int(fires[group][li][idx])
                h_n = int(hits[group][li][idx])
                tok_id = int(r["token"])
                claimed_p = float(r["p_token_given_feature"])
                chk_raw = r.get("check_share")
                chk = float(chk_raw) if (chk_raw is not None and math.isfinite(float(chk_raw))) else None
                b_p = float(bs[tok_id])
                if f_n > 0:
                    share = h_n / f_n
                    lift_f = (share / b_p) if b_p > 0 else None
                    surv_p = share >= 0.5 * claimed_p
                    surv_c = (share >= 0.5 * chk) if chk is not None else None
                    is_chance = share <= 1.5 * b_p
                else:
                    share = None
                    lift_f = None
                    surv_p = False
                    surv_c = False if chk is not None else None
                    is_chance = False
                recs.append({
                    "layer": li,
                    "feature": int(r["feature"]),
                    "token": tok_id,
                    "token_str": r.get("token_str", ""),
                    "which": r.get("which"),
                    "claimed_fires": int(r.get("fires", 0)),
                    "claimed_p": claimed_p,
                    "check_share": chk,
                    "claimed_lift": float(r.get("lift", 0.0)),
                    "claimed_base_p": float(r.get("base_p", 0.0)),
                    "fires_fresh": f_n,
                    "hits_fresh": h_n,
                    "share_fresh": round(share, 4) if share is not None else None,
                    "base_share_fresh": round(b_p, 6),
                    "lift_fresh": round(lift_f, 2) if lift_f is not None else None,
                    "survived_vs_p": bool(surv_p),
                    "survived_vs_check": surv_c,
                    "is_chance": bool(is_chance),
                })
            by_layer[li] = recs
        return by_layer

    recs_all = build_records("all")
    recs_oasst = build_records("fresh_oasst2")
    recs_other = build_records("other_fresh_chat")

    per_layer_summary = {str(li): summarize_records(recs_all[li]) for li in range(L)}
    flat_all = [r for li in range(L) for r in recs_all[li]]
    overall = summarize_records(flat_all)

    # Diagnostic breakdowns
    flat_oasst = [r for li in range(L) for r in recs_oasst[li]]
    flat_other = [r for li in range(L) for r in recs_other[li]]
    by_which = {}
    for wk in sorted({r["which"] for r in flat_all}):
        by_which[str(wk)] = summarize_records([r for r in flat_all if r["which"] == wk])

    # Token concentration of failures/survivals
    by_group = {
        "all_fresh": overall,
        "fresh_oasst2_only": summarize_records(flat_oasst),
        "other_fresh_chat_only": summarize_records(flat_other),
    }

    # Print compact table
    print("\n" + "=" * 96)
    print(f"FRESH NAME VERIFICATION  ({corpus_meta['total_windows']} win x {corpus_meta['win_len']} = "
          f"{corpus_meta['total_tokens']} tok | {a.sample}/layer | hook top-{a.pretop})")
    print("=" * 96)
    hdr = (f"{'Layer':<6} {'Samp':>5} {'Fired':>5} {'Zero':>4} {'Surv':>5} {'Surv/F':>7} {'Surv/S':>7} "
           f"{'MedMeas':>8} {'MedClm':>7} {'MedChk':>7} {'Chance':>6} {'Chn/F':>6}")
    print(hdr)
    print("-" * len(hdr))
    for li in range(L):
        s = per_layer_summary[str(li)]
        print(f"L{li:<5} {s['sampled']:>5} {s['fired']:>5} {s['zero_fires']:>4} {s['survived']:>5} "
              f"{100 * s['survived_rate_of_fired']:>6.1f}% {100 * s['survived_rate_of_sampled']:>6.1f}% "
              f"{s['median_measured_share']:>8.4f} {s['median_claimed_share']:>7.4f} "
              f"{s['median_check_share']:>7.4f} {s['chance']:>6} {100 * s['chance_rate_of_fired']:>5.1f}%")
    print("-" * len(hdr))
    o = overall
    print(f"{'ALL':<6} {o['sampled']:>5} {o['fired']:>5} {o['zero_fires']:>4} {o['survived']:>5} "
          f"{100 * o['survived_rate_of_fired']:>6.1f}% {100 * o['survived_rate_of_sampled']:>6.1f}% "
          f"{o['median_measured_share']:>8.4f} {o['median_claimed_share']:>7.4f} "
          f"{o['median_check_share']:>7.4f} {o['chance']:>6} {100 * o['chance_rate_of_fired']:>5.1f}%")
    print("=" * 96)

    print("\nBreakdown by subset:")
    for label, st in list(by_group.items()) + [(f"which={k}", v) for k, v in by_which.items()]:
        if st["fired"] == 0:
            print(f"  {label:<24} samp={st['sampled']:>4} fired=0")
            continue
        s5 = f"{100 * st['survived_fires_ge5_rate']:.1f}%" if st["survived_fires_ge5_rate"] is not None else "n/a"
        print(f"  {label:<24} samp={st['sampled']:>4} fired={st['fired']:>4} zero={st['zero_fires']:>3} "
              f"surv/F={100 * st['survived_rate_of_fired']:>5.1f}% surv/S={100 * st['survived_rate_of_sampled']:>5.1f}% "
              f"medMeas={st['median_measured_share']:.4f} medClm={st['median_claimed_share']:.4f} "
              f"chance={st['chance']:>3} ({100 * st['chance_rate_of_fired']:>4.1f}%) "
              f"surv_ge5={s5} (n={st['fires_ge5']})")

    # Save JSON
    result = {
        "ckpt": a.ckpt,
        "step": ck.get("step"),
        "best_val": ck.get("best_val"),
        "names_file": a.names,
        "names_source": names_doc.get("source"),
        "names_which_totals": dict(Counter(r.get("which") for li in range(L) for r in per_layer_names[str(li)])),
        "sampled_which_counts": dict(which_counts),
        "config": {
            "device": dev,
            "GLASSNET_TOPK": os.environ.get("GLASSNET_TOPK"),
            "pretop_hook": a.pretop,
            "sample_per_layer": a.sample,
            "seed": a.seed,
            "nwin": a.nwin,
            "win": a.win,
            "survived_rule": "fires_fresh > 0 and share_fresh >= 0.5 * p_token_given_feature",
            "chance_rule": "fires_fresh > 0 and share_fresh <= 1.5 * base_share_fresh",
        },
        "corpus": corpus_meta,
        "per_layer": per_layer_summary,
        "overall": overall,
        "by_group": by_group,
        "by_which": by_which,
        "per_layer_fresh_oasst2": {str(li): summarize_records(recs_oasst[li]) for li in range(L)},
        "per_layer_other_fresh_chat": {str(li): summarize_records(recs_other[li]) for li in range(L)},
        "elapsed_sec": round(time.time() - t0, 1),
        "sampled_features": {str(li): recs_all[li] for li in range(L)},
    }
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1)
    print(f"\n[verify] saved {a.out} | total elapsed {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
