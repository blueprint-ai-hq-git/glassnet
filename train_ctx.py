#!/usr/bin/env python3
"""train_ctx.py - train the 4 GlassNet ctx sizes (1M/10M/50M/100M) as multi-turn chat models.
Data: data/chat/train.txt (<user>/<assistant> roles, look-back quizzes injected).
Loss: assistant tokens only (high-guidance chat training); windows 128..1024 mixed.
100M uses gradient checkpointing + gradient accumulation (fits 6 GB, zero OOM).
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bpe import BPETokenizer
from glass_layer import DEV, RUNS
from glassnet_ctx import GlassNetCtx, CONFIGS

PROJ = os.path.dirname(os.path.abspath(__file__))
CHAT = os.path.join(PROJ, "data", "chat")
SIZES = ("1M", "10M", "50M", "100M")
SEQ_CHOICES = (128, 256, 512, 1024)
MICRO_BS = {"1M": {128: 16, 256: 8, 512: 4, 1024: 2},
            "10M": {128: 16, 256: 8, 512: 4, 1024: 2},
            "50M": {128: 8, 256: 4, 512: 2, 1024: 1},
            "100M": {128: 8, 256: 4, 512: 2, 1024: 1}}
ACCUM = {"1M": 1, "10M": 1, "50M": 2, "100M": 2}
USE_CKPT = {"1M": False, "10M": False, "50M": True, "100M": True}
ASSIST = 4  # <assistant> id


def tokenize_corpus():
    tok = BPETokenizer.load(os.path.join(CHAT, "tokenizer.json"))
    out = {}
    for split in ("train", "test"):
        txt = open(os.path.join(CHAT, "%s.txt" % split), encoding="utf-8").read()
        ids, flags = [], []
        cache = {}
        for line_i, line in enumerate(txt.split("\n<eos>\n")):
            conv_ids, conv_flags = [], []
            for part in line.split("\n"):
                key = part                                    # FULL string key - prefix keys collided
                if key not in cache:
                    cache[key] = tok.encode(part, add_bos=False)
                w = cache[key]
                # flags: 1 where the TARGET is assistant content (positions after <assistant>)
                f = [0] * len(w)
                seen_assist = False
                USER = 3
                for j, t in enumerate(w):
                    if t == ASSIST:
                        seen_assist = True
                        f[j] = 0
                    elif t == USER:
                        seen_assist = False
                        f[j] = 0
                    else:
                        f[j] = 1 if seen_assist else 0
                conv_ids += w
                conv_flags += f
            ids += conv_ids + [2]      # <eos>
            flags += conv_flags + [0]
        out[split] = (np.array(ids, dtype=np.uint16), np.array(flags, dtype=np.uint8))
        np.save(os.path.join(CHAT, "%s_ids.npy" % split), out[split][0])
        np.save(os.path.join(CHAT, "%s_flags.npy" % split), out[split][1])
        print(split, len(ids), "tokens cached | %.1f%% assistant-loss tokens"
              % (100 * out[split][1].mean()))
    return out


def load_corpus():
    return {s: (np.load(os.path.join(CHAT, "%s_ids.npy" % s)),
                np.load(os.path.join(CHAT, "%s_flags.npy" % s))) for s in ("train", "test")}


def sample_batch(corpus, seq, bs, rng):
    ids, flags = corpus
    hi = len(ids) - seq - 1
    x = np.empty((bs, seq), dtype=np.int64)
    y = np.empty((bs, seq), dtype=np.int64)
    m = np.empty((bs, seq), dtype=np.float32)
    for b in range(bs):
        s0 = rng.integers(0, hi)
        x[b] = ids[s0:s0 + seq]
        y[b] = ids[s0 + 1:s0 + seq + 1]
        m[b] = flags[s0 + 1:s0 + seq + 1]
    return (torch.from_numpy(x).to(DEV), torch.from_numpy(y).to(DEV), torch.from_numpy(m).to(DEV))


def train_size(size, corpus, steps=2000, lr=3e-4):
    """Overnight-hardened: rolling checkpoints every 500 steps (latest 3 + best-val),
    val eval every 500 steps, resume from the newest checkpoint if present."""
    torch.manual_seed(2026)
    m = GlassNetCtx(5656, size).to(DEV)
    rng = np.random.default_rng(0)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=(DEV == "cuda"))
    accum, micro = ACCUM[size], MICRO_BS[size]
    ck_dir = os.path.join(RUNS, "roll-%s" % size)
    os.makedirs(ck_dir, exist_ok=True)
    start_step, best_val, t0, tot, peak = 0, float("inf"), time.time(), 0, 0
    rolls = sorted([f for f in os.listdir(ck_dir) if f.startswith("step")])
    if rolls:
        st = torch.load(os.path.join(ck_dir, rolls[-1]), map_location=DEV, weights_only=False)
        m.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); scaler.load_state_dict(st["scaler"])
        start_step, best_val, tot = st["step"], st.get("best_val", float("inf")), st.get("tot", 0)
        print("   %s RESUMED from step %d (best_val %.4f)" % (size, start_step, best_val if best_val < 1e9 else -1))
    for step in range(start_step, steps):
        seq = int(rng.choice(SEQ_CHOICES))
        opt.zero_grad(set_to_none=True)
        for _ in range(accum):
            x, y, mask = sample_batch(corpus["train"], seq, micro[seq], rng)
            tot += x.numel()
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEV == "cuda")):
                if USE_CKPT[size]:
                    h = m.emb(x)
                    for blk in m.blocks:
                        if blk.local:
                            h = h + checkpoint(blk, h, 0, None, use_reentrant=False)[0]
                    lat = m.w_lat(m.w_lat_norm(h)).to(torch.float16)
                    for blk in m.blocks:
                        if not blk.local:
                            h = h + checkpoint(blk, h, 0, lat[0], use_reentrant=False)[0]
                    logits = m.head(m.final_norm(h))
                else:
                    logits, _ = m.forward_train(x)
                ls = F.cross_entropy(logits.reshape(-1, 5656).float(), y.reshape(-1), reduction="none")
                loss = (ls * mask.reshape(-1)).sum() / mask.sum()
            scaler.scale(loss / accum).backward()
        assert torch.isfinite(loss).all(), "NaN/Inf loss at step %d" % step
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)   # fp16 AMP spike guard (NaN caught at 50M step 986)
        scaler.step(opt); scaler.update()
        if step % 500 == 0 or step == steps - 1:
            # val snapshot on the held-out split
            m.eval()
            vloss, vacc, vn = 0.0, 0, 0
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEV == "cuda")):
                for _ in range(8):
                    x, y, mask = sample_batch(corpus["test"], 512, 4, np.random.default_rng(1))
                    if USE_CKPT[size]:
                        h = m.emb(x)
                        for blk in m.blocks:
                            if blk.local:
                                h = h + checkpoint(blk, h, 0, None, use_reentrant=False)[0]
                        lat = m.w_lat(m.w_lat_norm(h)).to(torch.float16)
                        for blk in m.blocks:
                            if not blk.local:
                                h = h + checkpoint(blk, h, 0, lat[0], use_reentrant=False)[0]
                        logits = m.head(m.final_norm(h))
                    else:
                        logits, _ = m.forward_train(x)
                    ls = F.cross_entropy(logits.reshape(-1, 5656).float(), y.reshape(-1), reduction="none")
                    vloss += (ls * mask.reshape(-1)).sum().item()
                    vacc += (((logits.argmax(-1) == y) & mask.bool()).sum().item())
                    vn += mask.sum().item()
            val, acc = vloss / vn, vacc / vn
            m.train()
            peak = max(peak, torch.cuda.max_memory_allocated() / 2**20)
            eta = (time.time() - t0) / max(1, step - start_step) * (steps - step - 1)
            assert torch.isfinite(torch.tensor(val)), "NaN val"
            print("   %s step %d | loss %.4f | val %.4f | acc %.4f | tok/s %.0f | VRAM %.0f MiB | ETA %.0f s"
                  % (size, step, float(loss), val, acc, tot / (time.time() - t0), peak, eta))
            # rolling checkpoints: keep latest 3 + best-val copy
            torch.save({"step": step, "model": m.state_dict(), "opt": opt.state_dict(),
                        "scaler": scaler.state_dict(), "best_val": best_val, "tot": tot},
                       os.path.join(ck_dir, "step%06d.pt" % step))
            rolls = sorted(os.listdir(ck_dir))
            extra = [f for f in rolls if f.startswith("best")]
            for f in [f for f in rolls if f.startswith("step")][:-3]:
                os.remove(os.path.join(ck_dir, f))
            if val < best_val:
                best_val = val
                torch.save({"step": step, "model": m.state_dict(), "best_val": best_val},
                           os.path.join(ck_dir, "best.pt"))
            torch.save({"state_dict": m.state_dict(), "size": size},
                       os.path.join(RUNS, "GLASSNET-CTX-%s.pt" % size))
    torch.save({"state_dict": m.state_dict(), "size": size}, os.path.join(RUNS, "GLASSNET-CTX-%s.pt" % size))
    # eval
    m.eval()
    vloss, vacc, vn = 0.0, 0, 0
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEV == "cuda")):
        for _ in range(24):
            seq = 512
            x, y, mask = sample_batch(corpus["test"], seq, 4, np.random.default_rng(1))
            logits, _ = m.forward_train(x)
            ls = F.cross_entropy(logits.reshape(-1, 5656).float(), y.reshape(-1), reduction="none")
            vloss += (ls * mask.reshape(-1)).sum().item()
            vacc += (((logits.argmax(-1) == y) & mask.bool()).sum().item())
            vn += mask.sum().item()
    res = {"size": size, "params_m": round(m.params_m(), 3), "steps": steps,
           "train_tokens": int(tot), "train_s": round(time.time() - t0, 1),
           "train_tokens_per_s": round(tot / (time.time() - t0)),
           "peak_train_vram_mib": round(peak),
           "fp16_weights_mib": round(m.params_m() * 1e6 * 2 / 2**20, 1),
           "val_loss": round(vloss / vn, 4), "val_acc": round(vacc / vn, 4),
           "local_kv_bytes": m.local_kv_bytes(), "latent_bytes_per_token": 1024}
    torch.save({"state_dict": m.state_dict(), "size": size}, os.path.join(RUNS, "GLASSNET-CTX-%s.pt" % size))
    del m
    torch.cuda.empty_cache()
    return res


def bench_inference(size):
    from glassnet_ctx import GlassNetStream
    ck = torch.load(os.path.join(RUNS, "GLASSNET-CTX-%s.pt" % size), map_location=DEV, weights_only=False)
    m = GlassNetCtx(5656, size).to(DEV)
    m.load_state_dict(ck["state_dict"])
    s = GlassNetStream(m, capacity=20000)
    s.ingest(list(range(6, 5000)), verbose_every=0)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    for _ in range(20):
        s.answer([6, 100, 200, 300], max_new=16)
    dt = (time.time() - t0) / 20
    return {"inf_ms_per_token": round(dt * 1000 / 16, 3), "inf_tokens_per_s": round(16 / dt),
            "inf_peak_vram_mib": round(torch.cuda.max_memory_allocated() / 2**20)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="all", choices=["prep", "train", "all"])
    ap.add_argument("--sizes", default="1M,10M,50M,100M")
    ap.add_argument("--steps", default="2000,2000,2000,10000",
                    help="per-size steps, e.g. 2000,2000,2000,10000")
    a = ap.parse_args()
    os.makedirs(EV, exist_ok=True) if False else None
    sizes = a.sizes.split(",")
    steps_map = dict(zip(SIZES, [int(x) for x in a.steps.split(",")]))
    if a.mode in ("prep", "all"):
        if not os.path.exists(os.path.join(CHAT, "train_ids.npy")):
            tokenize_corpus()
        else:
            print("token cache exists")
    if a.mode in ("prep",):
        return
    corpus = load_corpus()
    rj = os.path.join(RUNS, "GLASSNET-CTX-4SIZES.json")
    results = json.load(open(rj)) if os.path.exists(rj) else {}
    for size in a.sizes.split(","):
        print("== training %s ==" % size)
        r = train_size(size, corpus, steps=steps_map.get(size, 2000))
        r.update(bench_inference(size))
        results[size] = r
        print(json.dumps(r, indent=1))
        json.dump(results, open(rj, "w"), indent=1)


if __name__ == "__main__":
    main()
