ROOT = os.path.dirname(os.path.abspath(__file__))  # resolved from this file; no machine path
import os
"""Does a decoding guard fix the symbol attractor, or is the model itself the problem?

The readable model scores 31.50% next-token accuracy at 24 tokens of context and still collapses into `*`, `#`
and backtick runs within a few steps (`docs/GENERATION-REPORT.md`). Two possibilities:

  (a) the model's ranking is fine and unconstrained greedy decoding walks into a self-reinforcing loop, so a
      guard at decode time fixes the text;
  (b) the model genuinely prefers symbol tokens, so a guard only paints over a broken distribution.

This measures both readings with numbers, on the existing checkpoint, without training anything: it compares
plain greedy against three guards and reports repetition, symbol runs, and how much probability mass the guard
had to remove.

Guards: no-repeat of a 4-gram, a cap on consecutive identical symbol tokens, and a floor on the probability of
the chosen token (falling back to the best non-banned token).
"""
import argparse, json, re, sys
import numpy as np
sys.path.insert(0, ROOT)
from lens import api as L

ap = argparse.ArgumentParser()
ap.add_argument("ckpt", nargs="?", default="ROOT/lens/runs/chat/gpu_d512_s0_best.npz")
ap.add_argument("--len", type=int, default=24)
a = ap.parse_args()

WORDS = "ROOT/data/chat/prepared_mix_ctrl_honest/vocab_v12000.json"
words = json.load(open(WORDS))
stoi = {w: i for i, w in enumerate(words)}
UNK = words.index("<unk>")
m = L.load(a.ckpt, device="cpu")
W = m.W
ISSYM = np.array([bool(w) and not any(c.isalnum() for c in w) for w in words])

PROMPTS = ["hello , how are you ?", "what is your name ?", "the capital of france is",
           "two plus two equals", "i feel sad because", "the sea is",
           "how do i boil an egg ?", "what is 7 times 8 ?", "why is the sky blue ?",
           "write a sentence about a dog", "my favourite food is", "good morning , i want to"]


def enc(t):
    return [stoi.get(x, UNK) for x in re.findall(r"[A-Za-z']+|[0-9]+|[^\sA-Za-z0-9]", t.lower())]


def probs(ids):
    win = np.asarray(ids[-W:], dtype=np.int64)
    win = np.concatenate([np.zeros(W - len(win), dtype=np.int64), win])
    res = m.forward(win[None, :])
    lg = np.asarray(getattr(res["logits"], "data", res["logits"]), dtype=np.float64).reshape(-1)[:len(words)]
    lg[UNK] = -1e9
    z = np.exp(lg - lg.max())
    return z / z.sum(), lg


def generate(prompt, guard=None, n=a.len):
    ids = enc(prompt)
    out = list(ids)
    for _ in range(n):
        pr, lg = probs(out)
        banned = np.zeros(len(words), dtype=bool)
        if guard in ("norepeat", "both"):
            if len(out) >= 4:
                for j in range(len(out) - 3):
                    if out[j:j + 4 - 1] == out[-3:]:          # 3-token prefix matches -> ban its successor
                        banned[out[j + 3]] = True
        if guard in ("symrun", "both"):
            run = 0
            k = len(out) - 1
            while k >= 0 and ISSYM[out[k]] and out[k] == out[-1]:
                run += 1; k -= 1
            if run >= 2:
                banned |= ISSYM
        p = pr.copy(); p[banned] = 0.0
        if p.sum() <= 0:
            p = pr.copy()
        nxt = int(np.argmax(p))
        out.append(nxt)
    return out[len(ids):]


def stats(tok):
    syms = [i for i, t in enumerate(tok) if ISSYM[t]]
    longest = run = 0
    for t in tok:
        run = run + 1 if ISSYM[t] else 0
        longest = max(longest, run)
    grams = [tuple(tok[i:i + 4]) for i in range(max(0, len(tok) - 3))]
    return {"symbol_pct": 100.0 * len(syms) / max(1, len(tok)), "longest_symbol_run": longest,
            "distinct_4gram_pct": 100.0 * len(set(grams)) / max(1, len(grams))}


print("checkpoint %s | window %d | %d tokens generated per prompt | %d prompts"
      % (a.ckpt.split("/")[-1], W, a.len, len(PROMPTS)))
print()
for guard in (None, "norepeat", "symrun", "both"):
    rows = [stats(generate(q, guard)) for q in PROMPTS]
    agg = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
    print("%-10s symbol %5.1f%%   longest symbol run %4.1f   distinct 4-grams %5.1f%%"
          % (guard or "greedy", agg["symbol_pct"], agg["longest_symbol_run"], agg["distinct_4gram_pct"]))
print()
print("examples with the strongest guard:")
for q in PROMPTS[:6]:
    print("  %-26s -> %s" % (q, " ".join(words[i] for i in generate(q, "both", 16))))
