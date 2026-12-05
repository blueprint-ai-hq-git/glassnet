ROOT = os.path.dirname(os.path.abspath(__file__))  # resolved from this file; no machine path
import os
"""Boilerplate density per source: the variable the last falsification pointed at.

`CONV-ARM-FALSIFIED.md` recorded two things before this ran: the conversational corpora should carry far more
boilerplate tokens (turn markers, lone quotes, backticks) per conversation than the math/code corpora, and that is
what makes the copy path find a cheap attractor - not the corpus's repetition rate, which was already falsified as
the cause (38.32% conversational against 51.75% math/code, yet the conversational model loops worse).

Measured per source: share of tokens that are turn-marker or quote/backtick boilerplate, mean longest run of one
repeated token inside a conversation, and tokens per conversation.
"""
import json
import numpy as np

W = "ROOT/data/chat"
MARKERS = {"human", "assistant", "user", "system", "<|im_start|>", "<|im_end|>", "<|user|>", "<|assistant|>"}
QUOTES = {'"', "'", "`", "\u201c", "\u201d", "\u2018", "\u2019", "''", "``"}
SOURCES = [("prepared_ext_honest", "conversational: hh + oasst1 + ultrachat + orca_math"),
           ("prepared_kn2", "math/code/books: metamath, cosmo_math, hendrycks, openr1, textbooks, gutenberg, magicoder, codefeedback, opencode")]
print("PREDICTION (before measuring): conversational corpora carry far more boilerplate tokens per conversation.")
print()
print("%-22s %9s %9s %10s %10s %11s %9s" % ("source", "markers", "quotes", "any boiler", "longest run", "tok/conv", "symbols"))
for name, desc in SOURCES:
    d = W + "/" + name
    ids = np.load(d + "/ids_v12000.npy", mmap_mode="r")
    bounds = np.load(d + "/bounds_v12000.npy")
    vocab = json.load(open(d + "/vocab_v12000.json"))
    SYM = np.array([bool(w) and not any(c.isalnum() for c in w) for w in vocab])
    mk = np.array([w in MARKERS for w in vocab])
    qt = np.array([w in QUOTES for w in vocab])
    n_conv = len(bounds) - 1
    rng = np.random.default_rng(0)
    pick = rng.choice(n_conv, size=min(3000, n_conv), replace=False)
    tot_mk = tot_qt = tot = tot_sym = 0
    runs = []
    tok_per_conv = []
    for c in pick:
        a, b = int(bounds[c]), int(bounds[c + 1])
        if b - a < 8:
            continue
        seg = np.asarray(ids[a:b], dtype=np.int64)
        tot_mk += int(mk[seg].sum()); tot_qt += int(qt[seg].sum())
        tot_sym += int(SYM[seg].sum()); tot += len(seg)
        tok_per_conv.append(len(seg))
        best = cur = 1
        for i in range(1, len(seg)):
            cur = cur + 1 if seg[i] == seg[i - 1] else 1
            best = max(best, cur)
        runs.append(best)
    print("%-22s %8.2f%% %8.2f%% %9.2f%% %10.1f %10.0f %8.2f%%"
          % (name, 100 * tot_mk / tot, 100 * tot_qt / tot, 100 * (tot_mk + tot_qt) / tot,
             np.mean(runs), np.mean(tok_per_conv), 100 * tot_sym / tot))
    print("   %s" % desc)
print()
print("markers = turn-marker tokens; quotes = quote/backtick tokens; longest run = mean of the longest single-token")
print("repetition inside a sampled conversation")
