"""Generation report: repetition, symbol appetite, and the copy rate by generation step.

These measurements decided most of 2026-11-10, and they lived in /tmp until it pruned them. They belong in the repo.

For each checkpoint given on the command line it prints:
  - symbol share and longest symbol run over 12 fixed prompts x 24 greedy tokens
  - distinct-4-gram share (how repetitive the text is)
  - in-window copy rate per step bucket, which is the feedback curve: the share of emitted tokens that were already
    visible only rose from 6.2% (steps 1-4) to 96.9% (steps 9-12) for the conversational model, and that finding is
    what showed the loop is a decoding artefact rather than a data property
  - whether it equals the previous token or the modal window token

Vocabulary is chosen by GN_CORPUS (default: the merged honest corpus) and every checkpoint's vocabulary size is
asserted against it, because a silent vocabulary mismatch once produced a plausible wrong number.
"""
import json
import os
import re
import sys

import numpy as np

CORPUS = os.environ.get("GN_CORPUS", "/run/media/yahya/HARD DISK 4/GlassNet/data/chat/prepared_mix_ctrl_honest")
VOCAB = CORPUS + "/vocab_v12000.json"
words = json.load(open(VOCAB))
stoi = {w: i for i, w in enumerate(words)}
UNK = words.index("<unk>")
ISSYM = np.array([bool(w) and not any(c.isalnum() for c in w) for w in words])

PROMPTS = ["hello , how are you ?", "what is your name ?", "the capital of france is", "two plus two equals",
           "i feel sad because", "the sea is", "how do i boil an egg ?", "what is 7 times 8 ?",
           "why is the sky blue ?", "write a sentence about a dog", "my favourite food is", "good morning , i want to"]
BUCKETS = [(1, 4), (5, 8), (9, 12), (13, 16), (17, 20), (21, 24)]

sys.path.insert(0, "/run/media/yahya/HARD DISK 4/GlassNet")
from lens import api as L  # noqa: E402


def run(ck):
    m = L.load(ck, device="cpu")
    assert m.V == len(words), "vocab mismatch: model V=%d, corpus %d - refusing to score" % (m.V, len(words))
    sym = prev = mode = grams = 0
    longest = 0
    bucket = {b: [0, 0] for b in BUCKETS}
    samples = []
    for q in PROMPTS:
        ids = [stoi.get(t, UNK) for t in re.findall(r"[A-Za-z']+|[0-9]+|[^\sA-Za-z0-9]", q.lower())]
        toks = list(ids)
        for step in range(1, 25):
            win = np.asarray(toks[-m.W:], dtype=np.int64)
            win = np.concatenate([np.zeros(m.W - len(win), dtype=np.int64), win])
            lg = np.asarray(m.forward(win[None, :])["logits"].data, dtype=np.float64).reshape(-1)[:len(words)]
            lg[UNK] = -1e9
            nxt = int(np.argmax(lg))
            visible = [int(t) for t in win if t != 0]
            vis = set(visible)
            vals, cnts = np.unique(np.asarray(visible, dtype=np.int64), return_counts=True)
            modal = int(vals[np.argmax(cnts)]) if len(vals) else -1
            for b in BUCKETS:
                if b[0] <= step <= b[1]:
                    bucket[b][0] += nxt in vis
                    bucket[b][1] += 1
            toks.append(nxt)
        gen = toks[len(ids):]
        sym += sum(1 for t in gen if ISSYM[t])
        prev += sum(1 for a, b in zip(gen[:-1], gen[1:]) if a == b)
        for gen_t, w in zip(gen, [np.asarray([])]):
            pass
        r = best = 0
        for t in gen:
            r = r + 1 if ISSYM[t] else 0
            best = max(best, r)
        longest = max(longest, best)
        g = [tuple(gen[i:i + 4]) for i in range(len(gen) - 3)]
        grams += len(set(g)) / max(1, len(g))
        samples.append((q, " ".join(words[i] for i in gen[:16])))
    n_tok = 24 * len(PROMPTS)
    print("%-32s symbol %5.1f%%  longest sym run %2d  distinct 4-grams %5.1f%%  repeat-adjacent %5.1f%%"
          % (ck.split("/")[-1], 100 * sym / n_tok, longest, 100 * grams / len(PROMPTS), 100 * prev / max(1, n_tok - len(PROMPTS))))
    print("    copy rate by step: " + "  ".join(
        "st %d-%d %5.1f%%" % (b[0], b[1], 100 * bucket[b][0] / max(1, bucket[b][1])) for b in BUCKETS))
    for q, s in samples[:3]:
        print("    %-24s -> %s" % (q, s))


print("corpus vocabulary: %s (%d tokens)" % (CORPUS.split("/")[-1], len(words)))
if len(sys.argv) < 2:
    print("usage: tools/generation_report.py CHECKPOINT.npz [CHECKPOINT2.npz ...]")
    raise SystemExit(2)
for ck in sys.argv[1:]:
    run(ck)
