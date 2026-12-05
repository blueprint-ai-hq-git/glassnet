ROOT = os.path.dirname(os.path.abspath(__file__))  # resolved from this file; no machine path
import os
"""Where does the 40% self-repetition come from? Measured per source corpus.

`COPY-PENALTY-VERDICT.md` found the true next token is already visible in the window 40.33% of the time, which makes
copying correct two targets in five. The next question is which part of the corpus produces that, because the fix
is then a data decision rather than another loss term.

For each source corpus this measures, on its own held-out conversations: share of targets already visible in the
window (the repetition rate), symbol share, mean conversation length, and the accuracy a modal-window-token copier
would get - so every source has its own copy baseline.
"""
import json, sys
import numpy as np

W = "ROOT/data/chat"
SOURCES = [
    ("prepared_ext_honest", "conversational: hh + oasst1 + ultrachat + orca_math"),
    ("prepared_kn2", "knowledge/code: metamath, cosmo_math, hendrycks, openr1, textbooks, gutenberg, magicoder, codefeedback, opencode"),
]
WIN = 32
print("%-22s %10s %9s %8s %8s %9s %9s" % ("source", "tokens", "convs", "in-win", "modal", "sym%", "mean len"))
for name, desc in SOURCES:
    d = W + "/" + name
    try:
        ids = np.load(d + "/ids_v12000.npy", mmap_mode="r")
        bounds = np.load(d + "/bounds_v12000.npy")
        vocab = json.load(open(d + "/vocab_v12000.json"))
    except FileNotFoundError as e:
        print("%-22s MISSING (%s)" % (name, e))
        continue
    SYM = np.array([bool(w) and not any(c.isalnum() for c in w) for w in vocab])
    n_conv = len(bounds) - 1
    rng = np.random.default_rng(0)
    pick = rng.choice(n_conv, size=min(3000, n_conv), replace=False)
    inw = modal = tot = 0
    symc = symt = 0
    lens = []
    for c in pick:
        a, b = int(bounds[c]), int(bounds[c + 1])
        if b - a < WIN + 2:
            continue
        lens.append(b - a)
        s = int(rng.integers(a, b - WIN - 1))
        win = np.asarray(ids[s:s + WIN], dtype=np.int64)
        tgt = int(ids[s + WIN])
        vals, cnts = np.unique(win, return_counts=True)
        inw += int(tgt in set(int(v) for v in win))
        modal += int(int(vals[np.argmax(cnts)]) == tgt)
        symt += int(SYM[tgt]); symc += int(SYM[win].sum())
        tot += 1
    print("%-22s %10s %9s %7.2f%% %7.2f%% %8.2f%% %9.0f"
          % (name, "%.1fM" % (ids.shape[0] / 1e6), "%dK" % (n_conv // 1000),
             100 * inw / tot, 100 * modal / tot, 100 * symc / max(1, WIN * tot), np.mean(lens)))
    print("   %s" % desc)
print()
print("in-win  = share of targets already present in the window (this is the repetition the model can legitimately copy)")
print("modal   = accuracy of always predicting the most frequent token in the window")
