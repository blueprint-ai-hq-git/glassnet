#!/usr/bin/env python3
"""rl3_dense.py - RL on the 100M dense: BATCHED (all k samples in one forward loop
+ one batched backward). Same graded composite reward as rl2 (exact 1.0 / close 0.4 /
anti-repetition / anti-echo / format + exploration noise), orca-math + gsm8k-train
no-repeat queue, held-out gsm8k TEST eval-only, resume from latest.pt (shutdown law)."""
import json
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
from glassnet_ctx import GlassNetCtx
from math_gen import gen_mixed
from distill_b08_session_v2 import AdamW32

DATA = "data/gsm8k"
SRC = os.environ.get("RL3_SRC", os.path.join(RUNS, "roll-POOL-100M/final.pt"))
OUT_DIR = os.environ.get("RL3_OUT", os.path.join(RUNS, "roll-RL3-100M"))
STEPS = int(os.environ.get("RL3_STEPS", "13000"))
K = int(os.environ.get("RL3_K", "4"))
MAX_NEW = int(os.environ.get("RL3_MAX_NEW", "64"))
LR = float(os.environ.get("RL3_LR", "5e-5"))
TEMP = 0.9
EVAL_EVERY, CK_EVERY, EVAL_N = 400, 200, 32


def gold_num(ans):
    m = re.search(r"####\s*(-?[\d,]+(?:\.\d+)?)", ans)
    return m.group(1).replace(",", "") if m else None


def last_num(text):
    m = re.findall(r"-?\d+(?:\.\d+)?", text)
    return m[-1].replace(",", "") if m else None


def num_close(a, b):
    try:
        fa, fb = float(a), float(b)
        return fa == fb or abs(fa - fb) <= max(1.0, 0.05 * abs(fb))
    except ValueError:
        return False


def rep_fraction(gen):
    if len(gen) < 16:
        return 0.0
    tail = gen[-16:]
    return sum(1 for i in range(8, 16) if tail[i] == tail[i - 8]) / 8.0


def sample_batch(m, prompt_ids, k, max_new, temp, greedy=False):
    """k samples of one prompt, batched (B=k) - one forward per token total."""
    P = len(prompt_ids)
    x = torch.tensor([prompt_ids] * k, device=DEV)
    gens = [[] for _ in range(k)]
    ends = [False] * k
    for _ in range(max_new):
        with torch.no_grad():
            lg = m.forward_train(x)[0][:, -1].float()      # (k, V)
        nxt = torch.zeros(k, dtype=torch.long)
        for r in range(k):
            if ends[r]:
                continue
            last = lg[r].clone()
            for t in gens[r][-8:]:
                last[t] /= 1.15
            if greedy:
                nt = int(last.argmax())
            else:
                nt = int(torch.multinomial(torch.softmax(last / temp, -1), 1))
            nxt[r] = nt
            if nt == 2:
                ends[r] = True
            else:
                gens[r].append(nt)
        if all(ends):
            break
        x = torch.cat([x, nxt.unsqueeze(1).to(x.device)], 1)
    return gens, ends


def score_batch(gens, ends, q, gold):
    rewards = []
    for gen, ended in zip(gens, ends):
        text = tok.decode(gen)
        ln = last_num(text)
        r_math = 1.0 if (ln is not None and ln == gold) else (
            0.4 if (ln is not None and num_close(ln, gold)) else 0.0)
        r_rep = max(0.0, 1.0 - rep_fraction(gen))
        if q.lower()[:20] in text.lower()[:120]:
            r_rep = max(0.0, r_rep - 0.3)
        r_fmt = 1.0 if (ended or len(gen) >= MAX_NEW - 1) else 0.5
        rewards.append(0.7 * r_math + 0.2 * r_rep + 0.1 * r_fmt
                       + float(np.random.uniform(-0.02, 0.02)))
    return rewards


def rl_step(m, opt, prompt_ids, q, gold):
    gens, ends = sample_batch(m, prompt_ids, K, MAX_NEW, TEMP)
    rewards = score_batch(gens, ends, q, gold)
    adv = [r - (sum(rewards) / len(rewards)) for r in rewards]
    if max(abs(a) for a in adv) < 1e-6:
        return float(np.mean(rewards)), rewards, 0.0
    # batched backward: pad sequences to max len, mask = generated tokens only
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
        M[i, P - 1:L] = 1.0                     # generated part only
        M[i, :P - 1] = 0.0
    opt.zero_grad(set_to_none=True)
    lg = m.forward_train(X)[0]
    lp = torch.log_softmax(lg.float(), -1)
    sel = lp.gather(2, Y.unsqueeze(2)).squeeze(2)          # (K, T-1) token logprobs
    tok_lp = (sel * M).sum(1)                              # per-sample total
    a = torch.tensor(adv, dtype=torch.float32, device=DEV)
    loss = -(a * tok_lp).sum() / K
    loss.backward()
    gn = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
    if not torch.isfinite(torch.tensor(float(gn))):
        opt.zero_grad(set_to_none=True)
        return float(np.mean(rewards)), rewards, 0.0
    opt.step()
    return float(np.mean(rewards)), rewards, float(gn)


def solve_rate(m, pool, n):
    ok = 0
    for r in pool[:n]:
        ids = tok.encode("<user> " + r["q"] + "<assistant>", add_bos=False)
        if not ids:
            continue
        gens, _ = sample_batch(m, ids, 1, MAX_NEW, 0.0, greedy=True)
        ln = last_num(tok.decode(gens[0]))
        ok += 1 if ln == r["gold"] else 0
    return ok / max(1, n)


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
    test = [{"q": r["question"], "gold": gold_num(r["answer"])}
            for r in pq.read_table(os.path.join(DATA, "test-00000-of-00001.parquet")).to_pylist()]
    test = [r for r in test if r["gold"]][:EVAL_N]
    synth = [{"q": e["q"], "gold": re.sub(r"[^0-9.\-]", "", e["a"].split("=")[-1] if "=" in e["a"] else e["a"])}
             for e in gen_mixed(64, seed=123)]
    synth = [r for r in synth if r["gold"]][:16]
    print("[rl3] problems: %d train (gsm8k+orca) | %d gsm8k-test eval | %d synth eval"
          % (len(train), len(test), len(synth)), flush=True)

    ck = torch.load(SRC, map_location="cpu", weights_only=False)
    m = GlassNetCtx(5656, os.environ.get("RL3_SIZE", "100M"))
    m.load_state_dict(ck["state_dict"])
    m = m.to(DEV).train()
    del ck
    opt = AdamW32(list(m.parameters()), lr=LR, cpu_states=False)
    rng = np.random.default_rng(77)
    t0 = time.time()
    hist, best_hist = [], []
    START = 0
    ckp = os.path.join(OUT_DIR, "latest.pt")
    if os.path.exists(ckp):
        ckr = torch.load(ckp, map_location="cpu", weights_only=False)
        m.load_state_dict(ckr["state_dict"])
        START, hist = ckr["step"] + 1, ckr.get("hist", [])
        print("[rl3] RESUMED from step %d" % START, flush=True)
    else:
        bt, bs = solve_rate(m, test, len(test)), solve_rate(m, synth, len(synth))
        print("[rl3] PRE: gsm8k-test %.3f | synth %.3f" % (bt, bs), flush=True)
        hist.append((-1, bt, bs))
        torch.save({"state_dict": m.state_dict(), "step": 0, "hist": hist},
                   os.path.join(OUT_DIR, "latest.pt"))
    print("[rl3] from %s | graded reward batched | steps %d | k=%d max_new=%d"
          % (os.path.basename(SRC), STEPS, K, MAX_NEW), flush=True)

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
        mr, rewards, gn = rl_step(m, opt, prompt, r["q"], r["gold"])
        if step % 25 == 0:
            print("step %d | mean_r %.3f | %s | gn %.1f | %.0fs"
                  % (step, mr, ["%.2f" % x for x in rewards], gn, time.time() - t0),
                  flush=True)
        if (step + 1) % CK_EVERY == 0:
            torch.save({"state_dict": m.state_dict(), "step": step, "hist": hist},
                       os.path.join(OUT_DIR, "latest.pt"))
        if (step + 1) % EVAL_EVERY == 0:
            mt, ms = solve_rate(m, test, len(test)), solve_rate(m, synth, len(synth))
            hist.append((step, mt, ms))
            print("[rl3] EVAL step %d | gsm8k-test %.3f | synth %.3f" % (step, mt, ms),
                  flush=True)
            json.dump({"hist": hist}, open(os.path.join(OUT_DIR, "rl3_meta.json"), "w"), indent=1)
            if mt + ms >= max([h[1] + h[2] for h in hist[:-1]] or [0]):
                torch.save({"state_dict": m.state_dict(), "step": step},
                           os.path.join(OUT_DIR, "best.pt"))
    torch.save({"state_dict": m.state_dict(), "step": STEPS, "hist": hist},
               os.path.join(OUT_DIR, "final.pt"))
    print("[rl3] DONE", flush=True)


if __name__ == "__main__":
    main()
