#!/usr/bin/env python3
"""rl2_dense.py - RL v2 with a GRADED composite reward (user design, 2026-12-18):
no more all-zero groups. Every response gets scored:
  r_math: exact gold match = 1.0 | right-format close number = 0.4 | else 0.0
  r_rep:  1.0 - repetition fraction (8-token cycle loops) - echo-of-question penalty
  r_fmt:  1.0 if the reply ends cleanly (eos or stable stop) else 0.0
  reward = 0.7*r_math + 0.2*r_rep + 0.1*r_fmt + small exploration noise U(-0.02,0.02)
So a clean-but-wrong answer beats a broken one, loops directly lose reward, and the
group-relative advantage is NEVER zero because r_rep varies across samples.
Exact-match stays the top weight - the model is NOT a pre-coded answer machine;
wrong numbers still score less than right ones."""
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
SRC = os.environ.get("RL2_SRC", os.path.join(RUNS, "roll-POOL-100M/final.pt"))
OUT_DIR = os.environ.get("RL2_OUT", os.path.join(RUNS, "roll-RL2-100M"))
STEPS = int(os.environ.get("RL2_STEPS", "13000"))   # ~784 tok/step x 13k = ~10.2M RL tokens
K = int(os.environ.get("RL2_K", "4"))
MAX_NEW = 96
LR = float(os.environ.get("RL2_LR", "5e-5"))
TEMP = 0.9
EVAL_EVERY = 200


def gold_num(ans):
    m = re.search(r"####\s*(-?[\d,]+(?:\.\d+)?)", ans)
    return m.group(1).replace(",", "") if m else None


def last_num(text):
    m = re.findall(r"-?\d+(?:\.\d+)?", text)
    return m[-1].replace(",", "") if m else None


def num_close(a, b):
    try:
        fa, fb = float(a), float(b)
        if fa == fb:
            return True
        return abs(fa - fb) <= max(1.0, 0.05 * abs(fb))
    except ValueError:
        return False


def rep_fraction(gen):
    n = len(gen)
    if n < 16:
        return 0.0
    tail = gen[-16:]
    rep = sum(1 for i in range(8, 16) if tail[i] == tail[i - 8])
    return rep / 8.0


def sample_completion(m, prompt_ids, max_new, temp, greedy=False):
    x = torch.tensor(prompt_ids, device=DEV).unsqueeze(0)
    gen = []
    for _ in range(max_new):
        with torch.no_grad():
            lg = m.forward_train(x)[0]
        last = lg[0, -1].float().clone()
        for t in gen[-8:]:
            last[t] /= 1.15
        if greedy:
            nt = int(last.argmax())
        else:
            nt = int(torch.multinomial(torch.softmax(last / temp, -1), 1))
        gen.append(nt)
        if nt == 2:
            break
        x = torch.cat([x, torch.tensor([[nt]], device=DEV)], 1)
    return gen, (gen[-1] == 2 if gen else False)


def score(comps, ends, q, gold):
    rewards = []
    for c, ended in zip(comps, ends):
        text = tok.decode(c)
        r_math = 0.0
        ln = last_num(text)
        if ln is not None and ln == gold:
            r_math = 1.0
        elif ln is not None and num_close(ln, gold):
            r_math = 0.4
        r_rep = max(0.0, 1.0 - rep_fraction(c))
        if q.lower()[:20] in text.lower()[:120]:
            r_rep = max(0.0, r_rep - 0.3)          # echoing the question back
        r_fmt = 1.0 if ended else 0.5
        noise = float(np.random.uniform(-0.02, 0.02))
        rewards.append(0.7 * r_math + 0.2 * r_rep + 0.1 * r_fmt + noise)
    return rewards


def rl2_step(m, opt, prompt_ids, q, gold, k=K):
    comps, ends = [], []
    for _ in range(k):
        c, ended = sample_completion(m, prompt_ids, MAX_NEW, TEMP)
        comps.append(c)
        ends.append(ended)
    rewards = score(comps, ends, q, gold)
    adv = [r - (sum(rewards) / len(rewards)) for r in rewards]
    if max(abs(a) for a in adv) < 1e-6:
        return float(np.mean(rewards)), rewards, 0.0
    opt.zero_grad(set_to_none=True)
    for c, a in zip(comps, adv):
        if a == 0.0:
            continue
        ids = prompt_ids + c
        x = torch.tensor(ids[:-1], device=DEV).unsqueeze(0)
        y = torch.tensor(ids[1:], device=DEV)
        lg = m.forward_train(x)[0]
        lp = torch.log_softmax(lg[0].float(), -1)
        tgt = y[len(prompt_ids) - 1:]
        sel = lp.gather(1, tgt.unsqueeze(1)).squeeze(1)
        (-(a * sel.sum()) / k).backward()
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
        c, _ = sample_completion(m, ids, MAX_NEW, 0.0, greedy=True)
        ln = last_num(tok.decode(c))
        ok += 1 if (ln == r["gold"]) else 0
    return ok / max(1, n)


def main():
    os.makedirs(os.path.join(RUNS, "roll-RL2-50M"), exist_ok=True)
    global tok
    tok = BPETokenizer.load("data/chat/tokenizer.json")
    train = [{"q": r["question"], "gold": gold_num(r["answer"])}
             for r in pq.read_table(os.path.join(DATA, "train-00000-of-00001.parquet")).to_pylist()]
    train = [r for r in train if r["gold"]]
    test = [{"q": r["question"], "gold": gold_num(r["answer"])}
            for r in pq.read_table(os.path.join(DATA, "test-00000-of-00001.parquet")).to_pylist()]
    test = [r for r in test if r["gold"]][:64]
    synth = [{"q": e["q"], "gold": re.sub(r"[^0-9.\-]", "", e["a"].split("=")[-1] if "=" in e["a"] else e["a"])}
             for e in gen_mixed(64, seed=123)]
    synth = [r for r in synth if r["gold"]]
    # orca-math (MIT) joins the RL pool: harder, diverse word problems
    try:
        om_path = os.path.join(DATA, "orca-math-10k.jsonl")
        if os.path.exists(om_path):
            om = [json.loads(l) for l in open(om_path, encoding="utf-8")]
            train = train + om
            print("[rl2] orca-math added: %d problems" % len(om), flush=True)
    except Exception as e:
        print("[rl2] orca-math load skipped: %s" % str(e)[:120], flush=True)
    src = SRC
    ck = torch.load(src, map_location="cpu", weights_only=False)
    m = GlassNetCtx(5656, os.environ.get("RL2_SIZE", "100M"))
    m.load_state_dict(ck["state_dict"])
    m = m.to(DEV).train()
    del ck
    print("[rl2] from %s | own AdamW32 lr %g | steps %d | graded reward" %
          (os.path.basename(src), LR, STEPS), flush=True)
    opt = AdamW32(list(m.parameters()), lr=LR, cpu_states=False)
    rng = np.random.default_rng(77)
    t0 = time.time()
    bt, bs = solve_rate(m, test, len(test)), solve_rate(m, synth, len(synth))
    print("[rl2] PRE: gsm8k-test %.3f | synth %.3f" % (bt, bs), flush=True)
    hist = []
    START = 0
    ckp = os.path.join(OUT_DIR, "latest.pt")
    if os.path.exists(ckp):
        ckr = torch.load(ckp, map_location="cpu", weights_only=False)
        m.load_state_dict(ckr["state_dict"])
        START = ckr["step"] + 1
        hist = ckr.get("hist", [])
        del ckr
        opt = AdamW32(list(m.parameters()), lr=LR, cpu_states=False)
        print("[rl2] RESUMED from step %d" % START, flush=True)
    queue = []          # no-repeat problem queue: every problem served before reuse
    def next_problem():
        nonlocal queue
        if not queue:
            idx = rng.permutation(len(train))
            queue = list(idx)
        return train[int(queue.pop())]
    for step in range(START, STEPS):
        r = next_problem()
        prompt = tok.encode("<user> " + r["q"] + "<assistant>", add_bos=False)
        mr, rewards, gn = rl2_step(m, opt, prompt, r["q"], r["gold"], K)
        if step % 25 == 0:
            print("step %d | mean_r %.3f | %s | gn %.2f | %.0fs"
                  % (step, mr, ["%.2f" % x for x in rewards], gn, time.time() - t0), flush=True)
        if (step + 1) % EVAL_EVERY == 0:
            mt, ms = solve_rate(m, test, len(test)), solve_rate(m, synth, len(synth))
            hist.append((step, mt, ms))
            print("[rl2] EVAL step %d | gsm8k-test %.3f | synth %.3f" % (step, mt, ms), flush=True)
            torch.save({"state_dict": m.state_dict(), "step": step},
                       os.path.join(RUNS, "roll-RL2-50M/latest.pt"))
    ft, fs = solve_rate(m, test, len(test)), solve_rate(m, synth, len(synth))
    print("[rl2] POST: gsm8k-test %.3f (was %.3f) | synth %.3f (was %.3f)" % (ft, bt, fs, bs))
    torch.save({"state_dict": m.state_dict(), "step": STEPS},
               os.path.join(RUNS, "roll-RL2-50M/final.pt"))
    json.dump({"pre_test": bt, "post_test": ft, "pre_synth": bs, "post_synth": fs,
               "hist": hist}, open(os.path.join(RUNS, "roll-RL2-50M/rl2_meta.json"), "w"), indent=1)
    print("[rl2] DONE")


if __name__ == "__main__":
    main()
