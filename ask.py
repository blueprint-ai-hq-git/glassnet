#!/usr/bin/env python3
"""ask.py - ask a GlassNet chat checkpoint any list of questions (greedy, CPU).

Usage: python ask.py <ckpt.pt> [size] [max_new] [--set name]
Sets:  probe (the 16 standard questions) | math | code | hi | all (default: all)
Nothing hidden: raw decoded text, greedy (temperature 0), CPU only so the training GPU is untouched.
"""
import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from glassnet_ctx import GlassNetCtx
from bpe import BPETokenizer
import rl4_dense as R

HI = ["hi", "hello", "how are you?", "say hi"]

MATH = ["What is 2 + 2?", "What is 4 + 4?", "What is 5 + 5?", "What is 9 + 9?",
        "What is 10 - 3?", "What is 3 x 3?", "What is 6 x 6?", "What is 25 + 17?",
        "What is 100 - 1?", "What is half of 10?"]

CODE = ["What is Python?", "What is a variable?", "How do you add two numbers in Python?",
        "What does a for loop do?", "What is a function?", "How do I print hello in Python?",
        "What is a list?", "What is a dictionary?", "What is an if statement?",
        "Write code to add two numbers."]

SETS = {"hi": HI, "math": MATH, "code": CODE}


def main(argv=None):
    argv = sys.argv if argv is None else argv
    tok = BPETokenizer.load("data/chat/tokenizer.json")
    ckpt = argv[1]
    size = argv[2] if len(argv) > 2 and not argv[2].startswith("--") else "100M"
    max_new = int(argv[3]) if len(argv) > 3 and not argv[3].startswith("--") else 48
    setname = "all"
    if "--set" in argv:
        setname = argv[argv.index("--set") + 1]
    qs = []
    if setname in ("all", "hi"):
        qs += HI
    if setname in ("all", "math"):
        qs += MATH
    if setname in ("all", "code"):
        qs += CODE

    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    m = GlassNetCtx(5656, size)
    m.load_state_dict(ck["state_dict"])
    m = m.eval()

    print("== ask.py | %s | step %s | greedy | max_new=%d | set=%s =="
          % (ckpt, ck.get("step"), max_new, setname), flush=True)
    for q in qs:
        ids = tok.encode("<user> " + q + "<assistant>", add_bos=False)
        gens, ends = R.sample_rows(m, ids, 1, max_new, 0.0, greedy=True)
        g = gens[0]
        lf = R.rep_fraction(g)
        a = tok.decode(g).replace("\n", " ").strip()
        print("Q: %s" % q)
        print("   A: %s" % a)
        print("   eos=%s len=%d loop=%.2f" % (bool(ends[0]), len(g), lf), flush=True)


if __name__ == "__main__":
    main()
