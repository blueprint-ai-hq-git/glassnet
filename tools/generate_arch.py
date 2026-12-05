ROOT = os.path.dirname(os.path.abspath(__file__))  # resolved from this file; no machine path
import os
"""Greedy and sampled generation from the readable concept/answer architecture.

This is the test the direction now depends on: that architecture measurably learns conditional structure
(11.00% at one token of context, 31.50% at 24, against a 3.99% frequency baseline), so the question is whether
that shows up as usable continuations rather than frequency mush.

Usage: python3 tools/generate_arch.py CHECKPOINT.npz [--temp 0.0] [--len 20]
"""
import argparse, json, sys
import numpy as np
sys.path.insert(0, ROOT)
from lens import api as L

ap = argparse.ArgumentParser()
ap.add_argument("ckpt")
ap.add_argument("--temp", type=float, default=0.0)
ap.add_argument("--len", type=int, default=20)
ap.add_argument("--prompts", nargs="*", default=[
    "hello , how are you ?",
    "what is your name ?",
    "the capital of france is",
    "two plus two equals",
    "i feel sad because",
    "the sea is",
])
a = ap.parse_args()

words = json.load(open("ROOT/data/chat/prepared_mix_ctrl_honest/vocab_v12000.json"))
stoi = {w: i for i, w in enumerate(words)}
UNK = words.index("<unk>")
m = L.load(a.ckpt, device="cpu")
W = m.W
import re


def enc(t):
    return [stoi.get(x, UNK) for x in re.findall(r"[A-Za-z']+|[0-9]+|[^\sA-Za-z0-9]", t.lower())]


rng = np.random.default_rng(0)
print("checkpoint %s | window %d | temperature %.2f" % (a.ckpt.split("/")[-1], W, a.temp))
for q in a.prompts:
    ids = enc(q)[-W:]
    out = []
    for _ in range(a.len):
        win = np.concatenate([np.zeros(W - len(ids), dtype=np.int64), np.asarray(ids, dtype=np.int64)])[-W:]
        res = m.forward(np.asarray([win], dtype=np.int64))
        lg = np.asarray(getattr(res["logits"], "data", res["logits"]), dtype=np.float64).reshape(-1)[:m.V]
        lg[UNK] = -1e9
        if a.temp <= 0:
            nxt = int(np.argmax(lg))
        else:
            z = np.exp((lg - lg.max()) / a.temp); pr = z / z.sum()
            nxt = int(rng.choice(len(pr), p=pr))
        ids.append(nxt); out.append(words[nxt])
        if len(ids) > W:
            ids = ids[-W:]
    print("  %-28s -> %s" % (q, " ".join(out)))
