#!/usr/bin/env python3
"""probe_chat.py - ask a trained GlassNet chat model a list of questions (greedy).

Usage: python probe_chat.py <ckpt.pt> [size=100M] [max_new=64]

Shows, per question: the answer, its length, whether the model stopped by itself (<eos>).
Nothing is hidden: raw decoded text, greedy decoding (temperature 0).
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from glassnet_ctx import GlassNetCtx
from bpe import BPETokenizer
import rl4_dense as R


def main(argv=None):
    argv = sys.argv if argv is None else argv
    tok = BPETokenizer.load("data/chat/tokenizer.json")
    ckpt = argv[1]
    size = argv[2] if len(argv) > 2 else "100M"
    max_new = int(argv[3]) if len(argv) > 3 else 64

    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    m = GlassNetCtx(5656, size)
    m.load_state_dict(ck["state_dict"])
    m = m.to("cuda").eval()

    QS = [
        "hi, how are you today?",
        "What is your name?",
        "What is 2 + 2?",
        "What is 7 + 8?",
        "What is 12 x 12?",
        "What is the capital of France?",
        "What is the capital of Japan?",
        "Tell me about dogs",
        "What colour is the sky?",
        "How many days are in a week?",
        "Who wrote Romeo and Juliet?",
        "What is the boiling point of water in Celsius?",
        "What is the square root of 16?",
        "Thank you",
        "Good morning",
        "What do bees make?",
    ]

    print("== probe_chat | %s | step %s | greedy, max_new=%d ==" % (ckpt, ck.get("step"), max_new))
    n_stop = n_loop = 0
    for q in QS:
        ids = tok.encode("<user> " + q + "<assistant>", add_bos=False)
        gens, ends = R.sample_rows(m, ids, 1, max_new, 0.0, greedy=True)
        g = gens[0]
        lf = R.rep_fraction(g)
        n_stop += int(bool(ends[0]))
        n_loop += int(lf > 0)
        print("Q: %s" % q)
        print("   A: %s" % tok.decode(g).replace("\n", " ").strip())
        print("   stopped_by_eos=%s len=%d loop_fraction=%.2f" % (ends[0], len(g), lf))
    print("VERDICT: stop_by_eos %d/%d | loops %d/%d" % (n_stop, len(QS), n_loop, len(QS)))


if __name__ == "__main__":
    main()
