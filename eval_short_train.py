#!/usr/bin/env python3
"""eval_short_train.py - 2026-12-26: does a shortbase-arm checkpoint stop on its OWN short training rows?

Why: docs/history/SHORT-STOP-LADDER.md. The SHORTBASE arms all failed the held-out 5-probe gate
(stop 1/5 at EOSW=1 and EOSW=4, 0/5 at 48.8% short share). The 5 probes are held-out phrasings, so
"stop 1/5 on probes" confuses two things: did the model learn to stop on the short-direct rows at all,
or did it learn them and fail to generalise? This script separates them by generating greedily from
rows the arm was trained on (verbatim pool short-direct rows) with the exact training prompt.

Usage: python eval_short_train.py <ckpt.pt> [n_rows]
Prints stop rate, mean length, and exact-answer-match rate; exit 0 always.
"""
import json
import os
import random
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from glassnet_ctx import GlassNetCtx
from bpe import BPETokenizer
import rl4_dense as R

POOL = "data/pool10M_shortbase/pool.jsonl"
ckpt = sys.argv[1]
N = int(sys.argv[2]) if len(sys.argv) > 2 else 30
size = "100M"

tok = BPETokenizer.load("data/chat/tokenizer.json")

rows = []
with open(POOL, encoding="utf-8") as f:
    for line in f:
        r = json.loads(line)
        if r.get("src") == "short-direct":
            rows.append(r["text"])
rng = random.Random(7)
rows = rng.sample(rows, min(N, len(rows)))

ck = torch.load(ckpt, map_location="cpu", weights_only=False)
m = GlassNetCtx(5656, size)
m.load_state_dict(ck["state_dict"])
m = m.to("cuda").eval()

n_stop = n_match = n_loop = 0
lens = []
for text in rows:
    # training text is "<user> q\n<assistant> a<eos>"
    head, ans = text.split("<assistant> ", 1)
    prompt = head + "<assistant> "
    gold = ans.replace("<eos>", "")
    ids = tok.encode(prompt, add_bos=False)
    gens, ends = R.sample_rows(m, ids, 1, 64, 0.0, greedy=True)
    g = gens[0]
    made = tok.decode(g).strip()
    if ends[0]:
        n_stop += 1
    if R.rep_fraction(g) > 0:
        n_loop += 1
    if made.rstrip(". ") == gold.strip().rstrip(". "):
        n_match += 1
    lens.append(len(g))

print("== eval_short_train | %s | step %s | n=%d | %s ==" % (ckpt, ck.get("step"), len(rows), os.path.basename(os.path.dirname(ckpt))))
print("VERDICT: train_rows stop_by_eos %d/%d | exact_answer_match %d/%d | loops %d/%d | mean_len %.1f"
      % (n_stop, len(rows), n_match, len(rows), n_loop, len(rows), sum(lens) / len(lens)))
for text, g in list(zip(rows, [None]))[:0]:
    pass
