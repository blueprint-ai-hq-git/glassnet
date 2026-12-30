#!/usr/bin/env python3
"""eval_speech.py - the speech gate for checkpoint candidates.
Runs the same 5 questions on a checkpoint and prints: does it STOP by itself (<eos>),
does it loop, is the first word prompt-dependent, and the actual answers.

Usage: python eval_speech.py <ckpt.pt> [size]
Exit 0 always; prints a one-line VERDICT block for quick scanning.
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
    ckpt = argv[1] if len(argv) > 1 else "lens/runs/roll-CLEAN-POOL-100M/final.pt"
    size = argv[2] if len(argv) > 2 else "100M"
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    m = GlassNetCtx(5656, size)
    m.load_state_dict(ck["state_dict"])
    m = m.to("cuda").eval()

    QS = ["hi, how are you today?", "What is your name?", "Tell me about dogs",
          "What is 2 + 2?", "What is the capital of France?"]
    print("== eval_speech | %s | step %s ==" % (ckpt, ck.get("step")))
    n_stop = n_loop = 0
    firsts = []
    for q in QS:
        ids = tok.encode("<user> " + q + "<assistant>", add_bos=False)
        gens, ends = R.sample_rows(m, ids, 1, 64, 0.0, greedy=True)
        g = gens[0]
        lf = R.rep_fraction(g)
        if ends[0]:
            n_stop += 1
        if lf > 0:
            n_loop += 1
        firsts.append(g[0] if g else -1)
        print("Q: %s" % q)
        print("   A: %s" % tok.decode(g).replace("\n", " ")[:150])
        print("   stopped_by_eos=%s len=%d loop_fraction=%.2f" % (ends[0], len(g), lf))
    print("VERDICT: stop_by_eos %d/5 | loops %d/5 | distinct_first_tokens %d/5"
          % (n_stop, n_loop, len(set(firsts))))


if __name__ == "__main__":
    main()
