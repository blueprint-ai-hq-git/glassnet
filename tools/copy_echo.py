"""How much of what the model says is just "it was already in the window"?

The symbol mask cured the punctuation and the loop moved to words (`SYMBOL-MASK-VERDICT.md`), so the next question is
the echo itself rather than any token class. This measures, for every emitted token, whether it was already in the
window and in what role.

PREDICTION, recorded before measuring: the emitted token will be in the window far more often than chance, and the
dominant role will be "the most frequent token in the window" rather than "the token just before it". If the last
token wins instead, the mechanism is a plain bigram echo; if window-frequency wins, the model is choosing the
commonest thing it can see, which is a different fix.

Measured per step: whether the emitted token is in the window, whether it equals the previous token, whether it
equals the most frequent window token, and the model's total probability mass on tokens already in the window
against the share such tokens would get from a unigram distribution.
"""
import json, re, sys
import numpy as np
sys.path.insert(0, "/run/media/yahya/HARD DISK 4/GlassNet")
from lens import api as L

import os
CORPUS_DIR = os.environ.get("GN_CORPUS", "/run/media/yahya/HARD DISK 4/GlassNet/data/chat/prepared_mix_ctrl_honest")
V = CORPUS_DIR + "/vocab_v12000.json"
words = json.load(open(V))
stoi = {w: i for i, w in enumerate(words)}
UNK = words.index("<unk>")
PROMPTS = ["hello , how are you ?", "what is your name ?", "the capital of france is", "two plus two equals",
           "i feel sad because", "the sea is", "how do i boil an egg ?", "what is 7 times 8 ?",
           "why is the sky blue ?", "write a sentence about a dog", "my favourite food is", "good morning , i want to"]

# corpus unigram, to say what share of probability window tokens SHOULD get by frequency alone
ids = np.load("/run/media/yahya/HARD DISK 4/GlassNet/data/chat/prepared_mix_ctrl_honest/ids_v12000.npy", mmap_mode="r")
cnt = np.bincount(np.asarray(ids[:20_000_000], dtype=np.int64), minlength=len(words)).astype(np.float64)
uni = cnt / cnt.sum()

print("PREDICTION (before measuring): emitted tokens sit in the window far above chance, and the role that wins")
print("is 'most frequent token in the window', not 'the token just before it'.")
print()
print("%-30s %10s %10s %10s %12s %12s" % ("checkpoint", "in window", "== prev", "== mode", "window mass", "unigram exp"))
for ck in sys.argv[1:]:
    m = L.load(ck, device="cpu")
    assert m.V == len(words), "vocab mismatch: model V=%d, vocab file %d - refusing to score" % (m.V, len(words))
    Wn = m.W
    n = 0
    inw = prev = mode = 0
    mass_win = mass_exp = 0.0
    for q in PROMPTS:
        toks = [stoi.get(t, UNK) for t in re.findall(r"[A-Za-z']+|[0-9]+|[^\sA-Za-z0-9]", q.lower())]
        for _ in range(24):
            win = np.asarray(toks[-Wn:], dtype=np.int64)
            win = np.concatenate([np.zeros(Wn - len(win), dtype=np.int64), win])
            res = m.forward(win[None, :])
            lg = np.asarray(res["logits"].data, dtype=np.float64).reshape(-1)[:len(words)]
            lg[UNK] = -1e9
            z = np.exp(lg - lg.max()); pr = z / z.sum()
            nxt = int(np.argmax(pr))
            nz = win[win > 0]
            vals, counts = np.unique(nz, return_counts=True)
            mode_tok = int(vals[np.argmax(counts)]) if len(vals) else -1
            uniq = set(int(t) for t in nz)
            n += 1
            inw += nxt in uniq
            prev += (len(nz) > 0 and nxt == int(nz[-1]))
            mode += (nxt == mode_tok)
            mass_win += float(pr[list(uniq)].sum()) if uniq else 0.0
            mass_exp += float(uni[list(uniq)].sum()) if uniq else 0.0
            toks.append(nxt)
    print("%-30s %9.1f%% %9.1f%% %9.1f%% %11.1f%% %11.1f%%"
          % (ck.split("/")[-1], 100 * inw / n, 100 * prev / n, 100 * mode / n,
             100 * mass_win / n, 100 * mass_exp / n))
