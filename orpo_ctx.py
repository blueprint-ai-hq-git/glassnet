#!/usr/bin/env python3
"""orpo_ctx.py - Stage B: reward-free Dynamic Counterfactual ORPO (10M & 50M only).
NO scalar reward to hack. Per batch, FRESH randomized pairs (entities/numbers/scenarios):
 (a) Swapped-Context counterfactual: same question, modified earlier fact -> the stale or
     memorized reply is REJECTED, the context-grounded reply is CHOSEN.
 (b) Prompt-Echo / autocomplete loop: echoing the prompt, cut fragments, filler loops are
     REJECTED in favor of a real answer.
 (c) Ungrounded hallucination: when the fact is MISSING from the context, a confident
     invented answer is REJECTED in favor of grounded abstention.
ORPO loss (single stage, from the ORPO formulation): L = CE(y_w) + lambda * -log sigmoid
(beta * (logodds(y_w) - logodds(y_l))) where logodds(y) = mean_t [logsig(s_t) - logsig(-s_t)]
over the reference tokens s_t of the model's own logits. No reward model anywhere.
Seeds from the Stage-A BAL checkpoints. Live read-only X-Ray probe every 500 steps.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bpe import BPETokenizer
from glass_layer import DEV, RUNS
from glassnet_ctx import GlassNetCtx, GlassNetStream, cs, _rope
import math_gen
import xray_live
from train_balanced import gpu_temp

EOS = 2
N_HEADS = 4
BETA, LAM = 0.1, 1.0


def build_pairs(rng, tok, n_pairs=2):
    """Fresh dynamic counterfactual pairs: (ctx_ids, q_ids, chosen_ids, rejected_ids, mode)."""
    pairs = []
    for _ in range(n_pairs):
        mode = str(rng.choice(["swap", "echo", "missing"]))
        conv = math_gen.gen_recall_conv(seed=None)
        ctx = []
        for t in conv["turns"][:-2]:
            ctx += tok.encode(t + "\n", add_bos=False)
        if mode == "swap":
            fact = conv["fact"]
            stale = math_gen.gen_recall_conv(seed=None)["fact"]     # a DIFFERENT fresh fact
            q = "What was my %s check number?" % fact["code"]
            chosen = "Your %s check number was %d." % (fact["code"], fact["num"])
            rejected = "Your %s check number was %d." % (fact["code"], stale["num"])
        elif mode == "echo":
            ex = math_gen.gen_mixed(1, seed=None)[0]
            q = ex["q"]
            chosen = ex["a"]
            rejected = ex["q"] + " " + ex["q"][:20] + "..."          # echo + cut-off loop
        else:                                                        # missing -> grounded abstention
            absent = math_gen.gen_recall_conv(seed=None)["fact"]
            q = "What was my %s check number?" % absent["code"]
            chosen = ("You never told me a %s check number - I don't have that in our "
                      "conversation." % absent["code"])
            rejected = "Your %s check number was %d." % (absent["code"], absent["num"])
        pairs.append({"ctx": ctx, "q": tok.encode("<user> " + q + "\n<assistant>", add_bos=False),
                      "chosen": tok.encode(" " + chosen + "\n", add_bos=False) + [EOS],
                      "rejected": tok.encode(" " + rejected + "\n", add_bos=False) + [EOS],
                      "mode": mode})
    # per-turn output discipline: bounded lengths, BOTH continuations EOS-terminated so the
    # mean-token log-odds ratio is never skewed by raw length differences
    for p in pairs:
        assert len(p["chosen"]) <= 96 and len(p["rejected"]) <= 96, "ORPO continuation over cap"
        assert p["chosen"][-1] == EOS and p["rejected"][-1] == EOS, "ORPO pair missing EOS"
    return pairs


def cont_step(m, stream, cont_ids, bank_get):
    """One WITH-grad continuation chunk over a FIXED detached bank; returns per-token logits."""
    x = torch.tensor(cont_ids, dtype=torch.long, device=stream.dev).unsqueeze(0)
    T = x.shape[1]
    pos0 = stream.n
    h = m.emb(x)
    for li in range(m.n_local):
        blk = m.blocks[li]
        q, k, v = blk.qkv(h).chunk(3, dim=-1)
        c, s = cs(pos0, T, m.d, stream.ntk_base, stream.dev)
        hq = _rope(q, c, s)
        hk = _rope(k, c, s)
        hq = hq.view(1, T, N_HEADS, blk.hd_l).transpose(1, 2)
        hk = hk.view(1, T, N_HEADS, blk.hd_l).transpose(1, 2)
        hv = v.view(1, T, N_HEADS, blk.hd_l).transpose(1, 2)
        sc = hq @ hk.transpose(-1, -2) / (blk.hd_l ** 0.5)
        qpos = torch.arange(pos0, pos0 + T, device=stream.dev)[:, None]
        kpos = qpos.t()
        sc = sc.masked_fill(~(kpos <= qpos)[None, None], float("-inf"))
        att = torch.softmax(sc, -1) @ hv
        h = h + blk.proj(att.transpose(1, 2).reshape(1, T, m.d))
    lat_new = m.w_lat(m.w_lat_norm(h)).to(torch.float16)
    stream._write_lat(pos0, lat_new.detach()[0])
    bank = torch.cat([bank_get(0, pos0).detach(), lat_new[0]], dim=0)
    for li in range(m.n_local, m.n_layers):
        h, _ = m.blocks[li](h, pos0, bank, base=stream.ntk_base)
    hn = m.final_norm(h)
    return m.head(hn)[0]


def orpo_step(m, opt, tok, rng):
    """One optimizer step over fresh counterfactual pairs. Returns metric dict."""
    m.train()
    tot = {"loss": 0.0, "ce": 0.0, "orpo": 0.0, "margin": 0.0, "pairs": 0}
    for p in build_pairs(rng, tok, n_pairs=2):
        cap = len(p["ctx"]) + len(p["q"]) + max(len(p["chosen"]), len(p["rejected"])) + 8
        st = GlassNetStream(m, capacity=cap, gpu_keep=cap)
        st.m.train()
        with torch.no_grad():
            st.ingest(p["ctx"], verbose_every=0)
        lw = cont_step(m, st, p["q"] + p["chosen"], st._bank)
        st2 = GlassNetStream(m, capacity=cap, gpu_keep=cap)
        st2.m.train()
        with torch.no_grad():
            st2.ingest(p["ctx"], verbose_every=0)
        ll = cont_step(m, st2, p["q"] + p["rejected"], st2._bank)
        nc, nr = len(p["chosen"]), len(p["rejected"])
        sw = lw[-nc:]                                    # logits over chosen tokens
        sl = ll[-nr:]                                    # logits over rejected tokens
        yw = torch.tensor(p["chosen"], device=DEV)
        yl = torch.tensor(p["rejected"], device=DEV)
        ce = F.cross_entropy(sw, yw)
        lo_w = (F.logsigmoid(sw.gather(1, yw[:, None])[:, 0])
                - F.logsigmoid(-sw.gather(1, yw[:, None])[:, 0])).mean()
        lo_l = (F.logsigmoid(sl.gather(1, yl[:, None])[:, 0])
                - F.logsigmoid(-sl.gather(1, yl[:, None])[:, 0])).mean()
        orpo = -F.logsigmoid(BETA * (lo_w - lo_l))
        loss = ce + LAM * orpo
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(m.parameters(), 0.5)
        finite = bool(torch.isfinite(torch.tensor(float(gn)))) and bool(torch.isfinite(loss))
        if finite:
            opt.step()
        tot["loss"] += float(loss.detach()) if finite else float("nan")
        tot["ce"] += float(ce.detach()); tot["orpo"] += float(orpo.detach())
        tot["margin"] += float((lo_w - lo_l).detach()); tot["pairs"] += 1
        del st, st2
    torch.cuda.empty_cache()
    return {k: (round(v / max(1, tot["pairs"]), 4) if k != "pairs" else v) for k, v in tot.items()}


def run(size, steps=1500, lr=1e-5, tag="ORPO"):
    torch.manual_seed(2026)
    m = GlassNetCtx(5656, size).to(DEV)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.01)
    WARMUP = 100
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / WARMUP))       # linear warmup: protect the SFT anchor
    rng = np.random.default_rng(23)
    tok = BPETokenizer.load(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                         "data", "chat", "tokenizer.json"))
    ck_dir = os.path.join(RUNS, "roll-%s-%s" % (tag, size))
    os.makedirs(ck_dir, exist_ok=True)
    start, t0, best = 0, time.time(), float("inf")
    rolls = sorted([f for f in os.listdir(ck_dir) if f.startswith("step")])
    if rolls:
        st = torch.load(os.path.join(ck_dir, rolls[-1]), map_location=DEV, weights_only=False)
        m.load_state_dict(st["model"]); opt.load_state_dict(st["opt"])
        start = st["step"]; print("   %s %s RESUMED step %d" % (tag, size, start))
    else:
        src = os.path.join(RUNS, "GLASSNET-CTX-%s-BAL.pt" % size)
        if not os.path.exists(src):
            src = os.path.join(RUNS, "GLASSNET-CTX-%s.pt" % size)
        st = torch.load(src, map_location=DEV, weights_only=False)
        m.load_state_dict(st["state_dict"])
        print("   %s %s SEEDED from %s" % (tag, size, os.path.basename(src)))
    logs = []
    lr_cut = 0
    for step in range(start, steps):
        met = orpo_step(m, opt, tok, rng)
        sched.step()
        if step % 500 == 0 or step == steps - 1:
            if met["margin"] < 0 and lr_cut < 2:          # conservative auto-tune: halve lr, log it
                lr_cut += 1
                for gp in opt.param_groups:
                    gp["lr"] *= 0.5
                print("   margin %.3f < 0 at step %d -> lr halved to %.2e (auto-tune, logged)"
                      % (met["margin"], step, opt.param_groups[0]["lr"]))
            probe = xray_live.probe_all(m, tag="%s-%s@%d" % (tag, size, step))
            row = {"step": step, **{k: v for k, v in met.items() if k != "pairs"},
                   "gpu_temp_c": gpu_temp(),
                   "probe": {k: probe[k] for k in ("active_frac", "dead_feats", "necessity_drop",
                                                   "suff_drop", "sufficiency_survives") if k in probe}}
            logs.append(row)
            print("ORPO %s %s %d | loss %.4f | ce %.4f | orpo %.4f | margin %.3f | %dC | N-drop %.3f | S %.3f"
                  % (tag, size, step, met["loss"], met["ce"], met["orpo"], met["margin"],
                     row["gpu_temp_c"], row["probe"].get("necessity_drop", -1),
                     row["probe"].get("sufficiency_survives", -1)))
            json.dump(logs, open(os.path.join(RUNS, "ORPO-%s-%s.json" % (tag, size)), "w"), indent=1)
            torch.save({"step": step, "model": m.state_dict(), "opt": opt.state_dict(), "best_val": best},
                       os.path.join(ck_dir, "step%06d.pt" % step))
            for f in sorted([f for f in os.listdir(ck_dir) if f.startswith("step")])[:-3]:
                os.remove(os.path.join(ck_dir, f))
            torch.save({"state_dict": m.state_dict(), "size": size, "step": step,
                        "best_val": best_val if np.isfinite(best_val) else None},
                       os.path.join(RUNS, "GLASSNET-CTX-%s-%s.pt" % (size, tag)))
        if step and step % 2000 == 0:
            time.sleep(45)
    return {"size": size, "steps": steps}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", default="10M,50M")
    ap.add_argument("--steps", default="1500,1500")
    a = ap.parse_args()
    smap = dict(zip(("10M", "50M"), [int(x) for x in a.steps.split(",")]))
    for size in a.sizes.split(","):
        print("== ORPO %s ==" % size)
        run(size, steps=smap.get(size, 1500))


if __name__ == "__main__":
    main()
