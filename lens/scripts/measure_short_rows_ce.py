#!/usr/bin/env python3
"""measure_short_rows_ce.py - 2026-12-26: why is exact_answer_match 0/30 on the short-direct rows?

The selfchecks (lens/runs/shortbase_*_selfcheck.txt) report exact_answer_match 0/30 on rows the
arm was trained on, which allows two different stories:
  (a) the rows were never fit: teacher-forced CE on the gold answer is still high
  (b) they were fit: teacher-forced CE is low and the greedy decode is what goes wrong
This script separates them by measuring teacher-forced CE and token accuracy on the ANSWER
tokens of the same 30 rows eval_short_train.py samples (same rng seed 7), for a list of
checkpoints. No training, read-only, exits 0.

Usage: python measure_short_rows_ce.py <ckpt1.pt> [<ckpt2.pt> ...]   -> prints one line per ckpt
"""
import json
import os
import random
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from glassnet_ctx import GlassNetCtx
from bpe import BPETokenizer

POOL = "data/pool10M_shortbase/pool.jsonl"
N = 30
size = "100M"
CHUNK = 1023

tok = BPETokenizer.load("data/chat/tokenizer.json")
rows = []
with open(POOL, encoding="utf-8") as f:
    for line in f:
        r = json.loads(line)
        if r.get("src") == "short-direct":
            rows.append(r["text"])
rng = random.Random(7)
rows = rng.sample(rows, min(N, len(rows)))

# answer target positions: everything after <assistant> (id 4) up to and including <eos> (id 2)
prepared = []
for text in rows:
    ids = tok.encode(text, add_bos=False)
    flags = [0.0] * len(ids)
    on = False
    for i, t in enumerate(ids):
        if t == 4:
            on = True
        elif t == 3:
            on = False
        flags[i] = 1.0 if on else 0.0
        if t == 2:
            on = False
    prepared.append((ids, flags))
n_ans_tok = sum(int(sum(fl)) for _, fl in prepared)

dev = "cuda" if torch.cuda.is_available() else "cpu"
m = None
print("script: measure_short_rows_ce.py | n_rows %d | answer_tokens %d | pool %s" % (len(prepared), n_ans_tok, POOL))
for ckpt in sys.argv[1:]:
    if m is None:
        m = GlassNetCtx(5656, size).to(dev).eval()
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    m.load_state_dict(ck["state_dict"])
    step = ck.get("step")
    del ck
    tot_loss, tot_n, tot_ok = 0.0, 0, 0
    with torch.no_grad():
        for ids, flags in prepared:
            T = len(ids)
            s = 0
            while s < T - 1:
                e = min(s + CHUNK + 1, T)
                x = ids[s:e - 1]
                y = ids[s + 1:e]
                mm = flags[s + 1:e]
                if len(x) >= 2:
                    lg = m.forward_train(torch.tensor(x, device=dev).unsqueeze(0))[0][0].float()
                    mm_t = torch.tensor(mm, device=dev, dtype=torch.float32)
                    ce = torch.nn.functional.cross_entropy(lg, torch.tensor(y, device=dev), reduction="none")
                    tot_loss += float((ce * mm_t).sum())
                    tot_n += int(mm_t.sum())
                    tot_ok += int(((lg.argmax(-1) == torch.tensor(y, device=dev)).float() * mm_t).sum())
                s = e - 1
    print("CKPT %s | step %s | answer CE %.4f | answer token acc %.4f (%d/%d)"
          % (ckpt, step, tot_loss / max(1, tot_n), tot_ok / max(1, tot_n), tot_ok, tot_n))
print("DONE")
