#!/usr/bin/env python3
"""rl4_dense.py - RL with a CACHED incremental sampler (the 6s/step killer fix).
Sampling: per-row ring-buffer local KV (WINDOW=256) + fp16 latent bank (exactly the
GlassNetStream semantics: positions 0..n-1, global attention over the whole prefix
bank) -> per generated token the cost is ~1 token instead of a full-prefix forward.
The logprob backward step stays the proven batched forward_train (with grad).
A numerical equivalence check (cached logits vs forward_train logits) MUST pass
before any sampling is trusted (abort otherwise).
Reward, data queue, resume, held-out eval: identical to rl3 (same OUT_DIR)."""
import json
import math
import os
import re
import sys
import time

import numpy as np
import pyarrow.parquet as pq
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bpe import BPETokenizer
from glass_layer import DEV, RUNS
from glassnet_ctx import GlassNetCtx, N_HEADS, WINDOW, LATENT, BASE, cs, _rope
from math_gen import gen_mixed
from distill_b08_session_v2 import AdamW32

DATA = "data/gsm8k"
SRC = os.environ.get("RL4_SRC", os.path.join(RUNS, "roll-POOL-100M/final.pt"))
OUT_DIR = os.environ.get("RL4_OUT", os.path.join(RUNS, "roll-RL3-100M"))   # same run, terus
STEPS = int(os.environ.get("RL4_STEPS", "13000"))
K = int(os.environ.get("RL4_K", "4"))
MAX_NEW = int(os.environ.get("RL4_MAX_NEW", "64"))
LR = float(os.environ.get("RL4_LR", "5e-5"))
TEMP = 0.9
EVAL_EVERY, CK_EVERY, EVAL_N = 1000, 200, 32


class BatchCached:
    """Incremental generator for B rows (one prompt, k samples), semantics ==
    forward_train (pos0=0, ring 256, global over the full fp16 latent bank).
    B rows batched through every op: one small forward per generated token."""

    def __init__(self, m, B):
        self.m = m
        self.B = B
        self.dev = next(m.parameters()).device
        self.d = m.d
        self.hd_l = self.d // N_HEADS
        self.kbuf = [torch.zeros(B, N_HEADS, WINDOW, self.hd_l, dtype=torch.float16,
                                 device=self.dev) for _ in range(m.n_local)]
        self.vbuf = [torch.zeros_like(k) for k in self.kbuf]
        self.bank = None
        self.n = 0

    @torch.no_grad()
    def prefill(self, ids):
        m, dev, B = self.m, self.dev, self.B
        T = len(ids)
        x = torch.tensor(ids, dtype=torch.long, device=dev).unsqueeze(0) \
            .expand(B, T).contiguous()
        h = m.emb(x)
        for li in range(m.n_local):
            blk = m.blocks[li]
            hn_, _ = blk.n1(h, want_info=True)
            q, k, v = blk.qkv(hn_).chunk(3, -1)
            c, s = cs(0, T, self.d, BASE, dev)
            k = _rope(k, c, s)
            k = k.view(B, T, N_HEADS, self.hd_l).transpose(1, 2)
            v = v.view(B, T, N_HEADS, self.hd_l).transpose(1, 2)
            for j in range(T):
                p = j % WINDOW
                self.kbuf[li][:, :, p] = k[:, :, j].to(torch.float16)
                self.vbuf[li][:, :, p] = v[:, :, j].to(torch.float16)
            h, _ = blk(h, 0)
        lat = m.w_lat(m.w_lat_norm(h)).to(torch.float16)
        self.bank = lat.clone()
        self.n = T
        for li in range(m.n_local, m.n_layers):
            h, _ = m.blocks[li](h, 0, self.bank, base=BASE)
        return m.head(m.final_norm(h))[:, -1].float()

    @torch.no_grad()
    def step(self, toks):
        m, dev, B = self.m, self.dev, self.B
        h = m.emb(toks.view(B, 1))
        pos = self.n
        for li in range(m.n_local):
            blk = m.blocks[li]
            x_in = h
            hn_, _ = blk.n1(x_in, want_info=True)
            q, k, v = blk.qkv(hn_).chunk(3, -1)
            c, s = cs(pos, 1, self.d, BASE, dev)
            q, k = _rope(q, c, s), _rope(k, c, s)
            q = q.view(B, 1, N_HEADS, self.hd_l).transpose(1, 2)[:, :, 0].float()
            k = k.view(B, 1, N_HEADS, self.hd_l).transpose(1, 2)[:, :, 0]
            v = v.view(B, 1, N_HEADS, self.hd_l).transpose(1, 2)[:, :, 0]
            self.kbuf[li][:, :, pos % WINDOW] = k.to(torch.float16)
            self.vbuf[li][:, :, pos % WINDOW] = v.to(torch.float16)
            lo = max(0, pos - WINDOW + 1)
            slots = torch.arange(lo, pos + 1, device=dev) % WINDOW
            kk = self.kbuf[li][:, :, slots].float()
            vv = self.vbuf[li][:, :, slots].float()
            sc = torch.einsum("bhd,bhkd->bhk", q, kk) / math.sqrt(blk.hd_l)
            att = torch.einsum("bhk,bhkd->bhd", torch.softmax(sc, -1), vv)
            a = blk.proj(att.reshape(B, 1, self.d).to(x_in.dtype))
            x1 = x_in + a
            h2, _ = blk.n2(x1, want_info=True)
            f, _ = blk.ffn(h2, None)
            h = x1 + f
        lat = m.w_lat(m.w_lat_norm(h)).to(torch.float16)
        self.bank = torch.cat([self.bank, lat], 1)
        self.n = pos + 1
        for li in range(m.n_local, m.n_layers):
            h, _ = m.blocks[li](h, pos, self.bank, base=BASE)
        return m.head(m.final_norm(h))[:, -1].float()


def sample_rows(m, prompt_ids, k, max_new, temp, greedy=False):
    """k samples of one prompt through ONE batched cached sampler."""
    bc = BatchCached(m, k)
    logits = bc.prefill(prompt_ids)
    gens = [[] for _ in range(k)]
    ends = [False] * k
    for _ in range(max_new):
        nxt = torch.zeros(k, dtype=torch.long, device=DEV)
        any_new = False
        for r in range(k):
            if ends[r]:
                continue
            last = logits[r].clone()
            for t in gens[r][-8:]:
                last[t] /= 1.15
            nt = int(last.argmax()) if greedy else \
                int(torch.multinomial(torch.softmax(last / temp, -1), 1))
            if nt == 2:
                ends[r] = True
            else:
                gens[r].append(nt)
                nxt[r] = nt
                any_new = True
        if not any_new or all(ends):
            break
        logits = bc.step(nxt)
    return gens, ends


def gold_num(ans):
    mm = re.search(r"####\s*(-?[\d,]+(?:\.\d+)?)", ans)
    return mm.group(1).replace(",", "") if mm else None


def last_num(text):
    mm = re.findall(r"-?\d+(?:\.\d+)?", text)
    return mm[-1].replace(",", "") if mm else None


def num_close(a, b):
    try:
        fa, fb = float(a), float(b)
        return fa == fb or abs(fa - fb) <= max(1.0, 0.05 * abs(fb))
    except ValueError:
        return False


def rep_fraction(gen):
    """Short-loop detector: largest fraction of the last <=24 tokens that repeats
    with period 1..16 (>=0.75 counts as a loop). Catches 'veted Cerder, including its'
    style short loops that the old period-8 check missed."""
    if len(gen) < 12:
        return 0.0
    tail = gen[-24:]
    L = len(tail)
    best = 0.0
    for p in range(1, 17):
        if L < p + 4:
            break
        same = sum(1 for i in range(p, L) if tail[i] == tail[i - p]) / (L - p)
        if same > best:
            best = same
    return best if best >= 0.75 else 0.0


def score_batch(gens, ends, q, gold):
    rewards = []
    parts = []
    for gen, ended in zip(gens, ends):
        text = tok.decode(gen)
        ln = last_num(text)
        nums_in = re.findall(r"-?\d+(?:\.\d+)?", text)
        # FIX 2026-12-22: the 0.15 "any number" bonus got GAMED -> digit-soup loops.
        # Reward now: math 1.0 exact / 0.5 close; rep = 1 - short-loop fraction;
        # fmt = 1.0 ONLY if the model stopped by itself with <eos> (base data now
        # teaches <eos> after every answer). Zero-variance groups give zero advantage.
        if ln is not None and ln == gold:
            r_math = 1.0
        elif ln is not None and num_close(ln, gold):
            r_math = 0.5
        else:
            r_math = 0.0
        r_rep = max(0.0, 1.0 - rep_fraction(gen))
        if q.lower()[:20] in text.lower()[:120]:
            r_rep = max(0.0, r_rep - 0.3)
        r_fmt = 1.0 if ended else 0.0
        parts.append((r_math, r_rep, r_fmt))
        rewards.append(0.7 * r_math + 0.2 * r_rep + 0.1 * r_fmt)
    return rewards, parts


def rl_step(m, opt, prompt_ids, q, gold):
    gens, ends = sample_rows(m, prompt_ids, K, MAX_NEW, TEMP)
    rewards, parts = score_batch(gens, ends, q, gold)
    adv = [r - (sum(rewards) / len(rewards)) for r in rewards]
    if max(abs(a) for a in adv) < 1e-6:
        return float(np.mean(rewards)), rewards, 0.0, parts
    P = len(prompt_ids)
    seqs = [prompt_ids + g for g in gens]
    T = max(len(s) for s in seqs)
    X = torch.zeros((K, T - 1), dtype=torch.long, device=DEV)
    Y = torch.zeros((K, T - 1), dtype=torch.long, device=DEV)
    M = torch.zeros((K, T - 1), dtype=torch.float32, device=DEV)
    for i, s in enumerate(seqs):
        L = len(s) - 1
        X[i, :L] = torch.tensor(s[:-1])
        Y[i, :L] = torch.tensor(s[1:])
        M[i, P - 1:L] = 1.0
    opt.zero_grad(set_to_none=True)
    lg = m.forward_train(X)[0]
    lp = torch.log_softmax(lg.float(), -1)
    sel = lp.gather(2, Y.unsqueeze(2)).squeeze(2)
    tok_lp = (sel * M).sum(1)
    a = torch.tensor(adv, dtype=torch.float32, device=DEV)
    loss = -(a * tok_lp).sum() / K
    loss.backward()
    gn = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
    if not torch.isfinite(torch.tensor(float(gn))):
        opt.zero_grad(set_to_none=True)
        return float(np.mean(rewards)), rewards, 0.0, parts
    opt.step()
    return float(np.mean(rewards)), rewards, float(gn), parts


def solve_rate(m, pool, n):
    ok = 0
    for r in pool[:n]:
        ids = tok.encode("<user> " + r["q"] + "<assistant>", add_bos=False)
        if not ids:
            continue
        gens, _ = sample_rows(m, ids, 1, MAX_NEW, 0.0, greedy=True)
        ok += 1 if last_num(tok.decode(gens[0])) == r["gold"] else 0
    return ok / max(1, n)


def verify_cached(m):
    """Equivalence check: batched cached logits vs forward_train logits (B=2 rows).
    MUST match (max abs diff < 0.2) before sampling is trusted."""
    ids = [3, 10, 20, 30, 40, 50, 60, 70, 80, 90]
    B = 2
    with torch.no_grad():
        x = torch.tensor(ids, device=DEV).unsqueeze(0).expand(B, -1)
        ref = m.forward_train(x)[0][:, -1].float()
    bc = BatchCached(m, B)
    got = bc.prefill(ids)
    d0 = float((ref - got).abs().max())
    nt = int(got[0].argmax())
    with torch.no_grad():
        x2 = torch.tensor(ids + [nt], device=DEV).unsqueeze(0).expand(B, -1)
        ref2 = m.forward_train(x2)[0][:, -1].float()
    got2 = bc.step(torch.tensor([nt, nt], device=DEV))
    d1 = float((ref2 - got2).abs().max())
    print("[rl4] cached-vs-train max|dlogit| prefill %.4f | step %.4f" % (d0, d1), flush=True)
    return max(d0, d1) < 0.2


def main():
    global tok
    os.makedirs(OUT_DIR, exist_ok=True)
    tok = BPETokenizer.load("data/chat/tokenizer.json")
    train = [{"q": r["question"], "gold": gold_num(r["answer"])}
             for r in pq.read_table(os.path.join(DATA, "train-00000-of-00001.parquet")).to_pylist()]
    train = [r for r in train if r["gold"]]
    om_path = os.path.join(DATA, "orca-math-10k.jsonl")
    if os.path.exists(om_path):
        train += [json.loads(l) for l in open(om_path, encoding="utf-8")]
    if os.environ.get("RL4_SYNTH", "1") == "1":
        # curriculum: our own generator's fresh problems (add/sub/mul/cmp/multi) mixed in
        syn = [{"q": e["q"], "gold": str(e["ans"])} for e in gen_mixed(600, seed=4321)]
        # EASY tier (2026-12-22): 2-digit add/sub so the 100M model can actually land
        # exact answers now and then -> real advantage (GSM8K alone is unreachable).
        erng = np.random.default_rng(909)
        easy = []
        for _ in range(800):
            a_, b_ = int(erng.integers(10, 100)), int(erng.integers(10, 100))
            if erng.random() < 0.5:
                qq, aa = "%d + %d" % (a_, b_), a_ + b_
            else:
                qq, aa = "%d - %d" % (a_ + b_, b_), a_
            easy.append({"q": qq, "gold": str(aa)})
        train = train + syn + easy
        print("[rl4] synth curriculum: +%d gen_mixed +%d easy (total %d)"
              % (len(syn), len(easy), len(train)), flush=True)
    test = [{"q": r["question"], "gold": gold_num(r["answer"])}
            for r in pq.read_table(os.path.join(DATA, "test-00000-of-00001.parquet")).to_pylist()]
    test = [r for r in test if r["gold"]][:EVAL_N]
    synth = [{"q": e["q"], "gold": re.sub(r"[^0-9.\-]", "", e["a"].split("=")[-1] if "=" in e["a"] else e["a"])}
             for e in gen_mixed(64, seed=123)]
    synth = [r for r in synth if r["gold"]][:16]
    ck = torch.load(SRC, map_location="cpu", weights_only=False)
    m = GlassNetCtx(5656, os.environ.get("RL4_SIZE", "100M"))
    m.load_state_dict(ck["state_dict"])
    m = m.to(DEV).train()
    del ck
    if not verify_cached(m):
        print("[rl4] EQUIVALENCE FAIL - refusing to sample", flush=True)
        sys.exit(1)
    opt = AdamW32(list(m.parameters()), lr=LR, cpu_states=False)
    rng = np.random.default_rng(77)
    t0 = time.time()
    hist = []
    START = 0
    ckp = os.path.join(OUT_DIR, "latest.pt")
    if os.path.exists(ckp):
        ckr = torch.load(ckp, map_location="cpu", weights_only=False)
        m.load_state_dict(ckr["state_dict"])
        START, hist = ckr["step"] + 1, ckr.get("hist", [])
        print("[rl4] RESUMED from step %d | hist %s" % (START, hist[-2:]), flush=True)
    if not hist:
        bt, bs = solve_rate(m, test, len(test)), solve_rate(m, synth, len(synth))
        print("[rl4] PRE: gsm8k-test %.3f | synth %.3f" % (bt, bs), flush=True)
        hist.append((-1, bt, bs))
        torch.save({"state_dict": m.state_dict(), "step": START, "hist": hist},
                   os.path.join(OUT_DIR, "latest.pt"))
    print("[rl4] CACHED sampler | steps %d | k=%d max_new=%d | from step %d"
          % (STEPS, K, MAX_NEW, START), flush=True)
    queue = []

    def next_problem():
        nonlocal queue
        if not queue:
            queue = list(rng.permutation(len(train)))
        return train[int(queue.pop())]

    for step in range(START, STEPS):
        r = next_problem()
        prompt = tok.encode("<user> " + r["q"] + "<assistant>", add_bos=False)
        if not prompt:
            continue
        mr, rewards, gn, parts = rl_step(m, opt, prompt, r["q"], r["gold"])
        if step % 25 == 0:
            bm = float(np.mean([p[0] for p in parts]))
            br = float(np.mean([p[1] for p in parts]))
            bf = float(np.mean([p[2] for p in parts]))
            print("step %d | mean_r %.3f | %s | gn %.1f | math %.2f rep %.2f fmt %.2f | %.0fs"
                  % (step, mr, ["%.2f" % x for x in rewards], gn, bm, br, bf,
                     time.time() - t0), flush=True)
        if (step + 1) % CK_EVERY == 0:
            torch.save({"state_dict": m.state_dict(), "step": step, "hist": hist},
                       os.path.join(OUT_DIR, "latest.pt"))
        if (step + 1) % EVAL_EVERY == 0:
            mt, ms = solve_rate(m, test, len(test)), solve_rate(m, synth, len(synth))
            hist.append((step, mt, ms))
            print("[rl4] EVAL step %d | gsm8k-test %.3f | synth %.3f" % (step, mt, ms),
                  flush=True)
            json.dump({"hist": hist}, open(os.path.join(OUT_DIR, "rl4_meta.json"), "w"),
                      indent=1)
            if mt + ms >= max([h[1] + h[2] for h in hist[:-1]] or [0]):
                torch.save({"state_dict": m.state_dict(), "step": step},
                           os.path.join(OUT_DIR, "best.pt"))
    torch.save({"state_dict": m.state_dict(), "step": STEPS, "hist": hist},
               os.path.join(OUT_DIR, "final.pt"))
    print("[rl4] DONE", flush=True)


if __name__ == "__main__":
    main()
