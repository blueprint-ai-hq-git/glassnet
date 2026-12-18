#!/usr/bin/env python3
"""rl_dense.py - DENSE SPEAK DAY Phase C: honest GRPO-style RL on verifiable math.
- Model: the dense-day SFT best/final checkpoint (ctx 50M).
- Reward: EXACT gold-answer match only (GSM8K '#### N' gold or math_gen computed answer).
  No learned reward model, no test contamination: GSM8K TEST split is eval-only, forever.
- Advantage: group-relative (reward - group mean over k samples) - no value net, no critic.
- Eval every EVAL_EVERY steps: greedy solve-rate on 64 held-out GSM8K test problems
  + 32 held-out synth - reported vs the pre-RL baseline, honestly."""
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
CKPT_DIR = os.path.join(RUNS, "roll-SPEAK-50M")
OUT_DIR = os.path.join(RUNS, "roll-RL-50M")
STEPS = int(os.environ.get("RL_STEPS", "1500"))
K = 4
MAX_NEW = 96
LR = float(os.environ.get("RL_LR", "5e-5"))
TEMP = 0.9
EVAL_EVERY = 200


def gold_num(ans):
    m = re.search(r"####\s*(-?[\d,]+(?:\.\d+)?)", ans)
    if m:
        return m.group(1).replace(",", "")
    return None


def last_int(text):
    m = re.findall(r"-?\d+(?:\.\d+)?", text)
    return m[-1].replace(",", "") if m else None


def sample_completion(m, prompt_ids, max_new, temp, rep=1.15, greedy=False):
    x = torch.tensor(prompt_ids, device=DEV).unsqueeze(0)
    gen = []
    for _ in range(max_new):
        logits, _ = m.forward_train(x)
        last = logits[0, -1].float().clone()
        for t in gen[-8:]:
            last[t] /= rep
        if greedy:
            nt = int(last.argmax())
        else:
            nt = int(torch.multinomial(torch.softmax(last / temp, -1), 1))
        gen.append(nt)
        if nt == 2 or (len(gen) >= 16 and gen[-8:] == gen[-16:-8]):
            break
        x = torch.cat([x, torch.tensor([[nt]], device=DEV)], dim=1)
    return gen


def rl_step(m, opt, prompt_ids, gold, k=K):
    """One GRPO step: sample k, group-relative advantage, one backward on the batch."""
    comps = [sample_completion(m, prompt_ids, MAX_NEW, TEMP) for _ in range(k)]
    rewards = []
    for c in comps:
        text = tok.decode(c)
        r = 1.0 if last_int(text) == gold else 0.0
        rewards.append(r)
    adv = [r - (sum(rewards) / len(rewards)) for r in rewards]
    if max(abs(a) for a in adv) < 1e-6:
        return float(np.mean(rewards)), rewards, 0.0     # all-same group: no signal, skip
    opt.zero_grad(set_to_none=True)
    total_lp = 0.0
    for c, a in zip(comps, adv):
        if a == 0.0:
            continue
        ids = prompt_ids + c
        x = torch.tensor(ids[:-1], device=DEV).unsqueeze(0)
        y = torch.tensor(ids[1:], device=DEV)
        logits, _ = m.forward_train(x)
        lp = torch.log_softmax(logits[0].float(), -1)
        tgt = y[len(prompt_ids) - 1:]
        sel = lp.gather(1, tgt.unsqueeze(1)).squeeze(1)      # logprob of GENERATED tokens only
        loss = -(a * sel.sum())
        (loss / max(1, len(comps))).backward()
        total_lp += float(sel.sum().detach())
    gn = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
    if not torch.isfinite(torch.tensor(float(gn))):
        opt.zero_grad(set_to_none=True)
        return float(np.mean(rewards)), rewards, 0.0
    opt.step()
    return float(np.mean(rewards)), rewards, float(gn)


def solve_rate(m, pool, n, greedy=True):
    ok, tot = 0, 0
    for r in pool[:n]:
        ids = tok.encode("<user> " + r["q"] + "<assistant>", add_bos=False)
        c = sample_completion(m, ids, MAX_NEW, 0.0, greedy=True)
        tot += 1
        if last_int(tok.decode(c)) == r["gold"]:
            ok += 1
    return ok / max(1, tot)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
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
    print("RL data: %d gsm8k train | %d held-out test | %d synth held-out" %
          (len(train), len(test), len(synth)), flush=True)

    src = os.path.join(CKPT_DIR, "final.pt") if os.path.exists(os.path.join(CKPT_DIR, "final.pt")) \
        else os.path.join(CKPT_DIR, "best.pt")
    ck = torch.load(src, map_location="cpu", weights_only=False)
    m = GlassNetCtx(5656, "50M")
    m.load_state_dict(ck["state_dict"])
    m = m.to(DEV)
    m.train()
    del ck
    print("RL from %s | own AdamW32 lr %g | steps %d" % (os.path.basename(src), LR, STEPS), flush=True)
    opt = AdamW32(list(m.parameters()), lr=LR, cpu_states=False)
    rng = np.random.default_rng(41)
    t0 = time.time()
    base_t = solve_rate(m, test, len(test))
    base_s = solve_rate(m, synth, len(synth))
    print("PRE-RL solve rate: gsm8k-test %.3f | synth %.3f" % (base_t, base_s), flush=True)
    hist = []
    for step in range(STEPS):
        r = train[int(rng.integers(0, len(train)))] if rng.random() < 0.5 else synth[int(rng.integers(0, len(synth)))]
        prompt = tok.encode("<user> " + r["q"] + "<assistant>", add_bos=False)
        mr, rewards, gn = rl_step(m, opt, prompt, r["gold"], K)
        if step % 25 == 0:
            print("step %d | mean_r %.3f | group %s | gn %.2f | %.0fs"
                  % (step, mr, rewards, gn, time.time() - t0), flush=True)
        if (step + 1) % EVAL_EVERY == 0:
            mt = solve_rate(m, test, len(test))
            ms = solve_rate(m, synth, len(synth))
            hist.append((step, mt, ms))
            print("EVAL step %d | gsm8k-test %.3f | synth %.3f" % (step, mt, ms), flush=True)
            torch.save({"state_dict": m.state_dict(), "step": step}, os.path.join(OUT_DIR, "latest.pt"))
    ft = solve_rate(m, test, len(test))
    fs = solve_rate(m, synth, len(synth))
    print("POST-RL: gsm8k-test %.3f (was %.3f) | synth %.3f (was %.3f)" % (ft, base_t, fs, base_s))
    torch.save({"state_dict": m.state_dict(), "step": STEPS}, os.path.join(OUT_DIR, "final.pt"))
    json.dump({"base_test": base_t, "final_test": ft, "base_synth": base_s, "final_synth": fs,
               "hist": hist}, open(os.path.join(OUT_DIR, "rl_meta.json"), "w"), indent=1)
    print("RL DONE")


if __name__ == "__main__":
    main()
