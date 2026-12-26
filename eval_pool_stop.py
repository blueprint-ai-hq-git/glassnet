#!/usr/bin/env python3
"""eval_pool_stop.py - 2026-12-26: does the checkpoint stop in the TRAINING format?

eval_speech.py builds prompts as "<user> Q<assistant>" (no newline). The pool text is
"<user> Q\n<assistant> A<eos>". This script asks the same 5 gate questions in BOTH formats
and 5 in-pool rows, greedy 64 tokens, and reports whether <eos> is emitted.
"""
import os, sys, json
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from glassnet_ctx import GlassNetCtx
from bpe import BPETokenizer
import rl4_dense as R

tok = BPETokenizer.load("data/chat/tokenizer.json")
ckpt = sys.argv[1]
ck = torch.load(ckpt, map_location="cpu", weights_only=False)
m = GlassNetCtx(5656, "100M"); m.load_state_dict(ck["state_dict"]); m = m.to("cuda").eval()
QS = ["hi, how are you today?", "What is your name?", "Tell me about dogs",
      "What is 2 + 2?", "What is the capital of France?"]

def run(label, prompt):
    ids = tok.encode(prompt, add_bos=False)
    gens, ends = R.sample_rows(m, ids, 1, 64, 0.0, greedy=True)
    g = gens[0]
    print("%s | stop=%s len=%d | %s" % (label, bool(ends[0]), len(g), tok.decode(g).replace("\n", " ")[:110]))
    return bool(ends[0])

for fmt, lab in (("<user> %s<assistant>", "OLD-GATE(no \\n)"), ("<user> %s\n<assistant>", "TRAIN-FMT(\\n)")):
    s = 0
    for q in QS:
        s += run("%s %r" % (lab, q[:30]), fmt % q)
    print("== %s: stop %d/5" % (lab, s))
rows = [json.loads(l) for l in open("data/pool_short_conv/chat_short_conv.jsonl", encoding="utf-8")]
s = 0
for r in rows[500:505]:
    q = r["text"].split("\n<assistant> ")[0].replace("<user> ", "")
    s += run("IN-POOL %r" % q[:40], "<user> %s\n<assistant> " % q)
print("== IN-POOL: stop %d/5" % s)
