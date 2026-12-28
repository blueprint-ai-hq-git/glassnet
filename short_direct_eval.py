#!/usr/bin/env python3
"""short_direct_eval.py - does the model answer arithmetic it WAS trained on?

The 1,555 'short-direct' rows of poolBIG teach arithmetic like
"<user> What is 28 + 26?<assistant> It is 54.<eos>" and "What is 2 + 23?<assistant> It is 25.<eos>".
This samples N of those rows, asks the model the same question (greedy, same decoding as
probe_chat.py) and reports exact-answer accuracy, next to the 16-question probe's 0/16.
That separates "never saw the question" from "saw it and still cannot answer".

Usage: python short_direct_eval.py [ckpt] [size=100M] [n=40] [max_new=24]
"""
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from glassnet_ctx import GlassNetCtx
from bpe import BPETokenizer
import rl4_dense as R

ckpt = sys.argv[1] if len(sys.argv) > 1 else "lens/runs/roll-BIG2-100M/best.pt"
size = sys.argv[2] if len(sys.argv) > 2 else "100M"
N = int(sys.argv[3]) if len(sys.argv) > 3 else 40
max_new = int(sys.argv[4]) if len(sys.argv) > 4 else 24

tok = BPETokenizer.load("data/chat/tokenizer.json")
ck = torch.load(ckpt, map_location="cpu", weights_only=False)
m = GlassNetCtx(5656, size)
m.load_state_dict(ck["state_dict"])
m = m.to("cuda").eval()
print("ckpt %s | step %s | best_val %s" % (ckpt, ck.get("step"), ck.get("best_val")))

rows = []
with open("data/poolBIG/pool.jsonl", encoding="utf-8") as f:
    for line in f:
        if '"short-direct"' in line:
            t = json.loads(line)["text"]
            if "\n<assistant> " in t:
                q, a = t.split("\n<assistant> ", 1)
                if any(ch.isdigit() for ch in a):
                    rows.append((q.replace("<user> ", "").strip(), a.replace("<eos>", "").strip()))
print("train-on arithmetic rows available:", len(rows))
rows = rows[:N]


def norm(s):
    s = s.lower().replace("<eos>", "").strip().strip(".")
    for w in ("it is ", "it's ", "the answer is ", "answer: ", "is "):
        if s.startswith(w):
            s = s[len(w):].strip()
    return "".join(ch for ch in s if ch.isalnum())


hit = 0
for i, (q, gold) in enumerate(rows):
    ids = tok.encode("<user> " + q + "<assistant>", add_bos=False)
    gens, ends = R.sample_rows(m, ids, 1, max_new, 0.0, greedy=True)
    g = tok.decode(gens[0]).strip()
    ok = norm(gold) in norm(g) or norm(g) == norm(gold)
    hit += ok
    if i < 15:
        print("Q: %-30s GOLD %-14r GOT %-40r %s" % (q[:30], gold, g[:40], "OK" if ok else ""))
print("IN-POOL ARITHMETIC exact %d/%d" % (hit, len(rows)))
json.dump({"ckpt": ckpt, "step": ck.get("step"), "n": len(rows), "exact": hit},
          open("lens/runs/SHORT-DIRECT-EVAL.json", "w"), indent=1)
