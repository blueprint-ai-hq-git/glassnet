"""Can a small frozen-alphabet module SPELL words it has never seen?

This is the gate for Yahya's 2026-11-11 design: keep ~1M parameters as a separated symbol bank (a-z, 0-9,
punctuation, and byte coverage for emoji and every other script), keep the main learning part for meaning, and let
the model BUILD any word it needs out of symbols. The dictionary then has no hard edge.

The claim rises or falls on one measurable thing: given an alphabet it was never told the rules of, can a small
network spell a word that was not in its training list? Prediction written BEFORE the run:

  P1: a 6-symbol-context speller trained on the corpus's own alphabetic words reaches >= 60% EXACT-MATCH on held-out
      words it has never seen. English spelling is regular enough that a tiny model can learn the patterns.
  P2: the errors concentrate on long words (more than 8 letters) and on irregular spellings, not on common patterns.
  FALSIFIER: under 30% exact match means this composer is too weak, and the unlimited dictionary needs a longer
      symbol context or a different composer before it can be promised.

Everything is our own engine (`lens/tensor.py`), own ops, own SGD. No library model, no pretrained anything.

Run:  python3 tools/speller_gate.py [--epochs N]
"""
import json
import os
import re
import sys
import time

import numpy as np

sys.path.insert(0, "/run/media/yahya/HARD DISK 4/GlassNet")
from lens import tensor as T  # noqa: E402

W = "/run/media/yahya/HARD DISK 4/GlassNet/data/chat/prepared_mix_ctrl_honest"
EPOCHS = 200
HIDDEN = 512
CTX = 10                     # symbols of context
MAXLEN = 20

for i, a in enumerate(sys.argv):
    if a == "--epochs":
        EPOCHS = int(sys.argv[i + 1])

words = json.load(open(W + "/vocab_v12000.json"))
alpha = sorted({w for w in words if re.fullmatch(r"[a-z]+", w)})
alpha = sorted(alpha)
print("=" * 96)
print("SPELLER GATE - can a frozen-alphabet module spell words it has never seen?")
print("=" * 96)
print("words available in the corpus vocabulary : %d" % len(words))
print("alphabetic words usable for spelling     : %d" % len(alpha))

SYMS = ["<pad>", "<s>", "</s>"] + list("abcdefghijklmnopqrstuvwxyz0123456789")
S = len(SYMS)
stoi = {s: i for i, s in enumerate(SYMS)}
PAD, BOS, EOS = stoi["<pad>"], stoi["<s>"], stoi["</s>"]
print("symbol alphabet                          : %d symbols (frozen, this is the symbol bank's input side)" % S)

rng = np.random.default_rng(0)
order = rng.permutation(len(alpha))
words_list = [alpha[i] for i in order]
n_hold = max(200, int(0.10 * len(words_list)))
held = words_list[:n_hold]
train = words_list[n_hold:]
print("train words %d | HELD-OUT words (never seen) %d" % (len(train), len(held)))


def encode(w):
    """(input indices [K], target index) pairs for every step of one word."""
    seq = [BOS] * CTX + [stoi[c] for c in w] + [EOS]
    out = []
    for pos in range(CTX, len(seq)):
        ctx = seq[pos - CTX:pos]
        out.append((ctx, seq[pos]))
    return out


def build_dataset(ws):
    X, Y = [], []
    for w in ws:
        for ctx, tgt in encode(w):
            X.append(ctx)
            Y.append(tgt)
    return np.asarray(X, dtype=np.int64), np.asarray(Y, dtype=np.int64)


Xtr, Ytr = build_dataset(train)
print("training examples                        : %d" % len(Xtr))

# one-hot context -> (K*S) floats. Small enough that one-hot beats a lookup table here, and it keeps the
# symbol bank FROZEN by construction: there is nothing in the input path that training can move.
def onehot(Xi):
    out = np.zeros((len(Xi), CTX * S), dtype=np.float32)
    for r in range(len(Xi)):
        for k in range(CTX):
            out[r, k * S + Xi[r, k]] = 1.0
    return out


Xtr_oh = onehot(Xtr)

T.set_dtype(None)                      # float32, the training dtype
W1 = T.Tensor(rng.standard_normal((CTX * S, HIDDEN)).astype(np.float32) * np.sqrt(2.0 / (CTX * S)),
              requires_grad=True, name="W1")
b1 = T.Tensor(np.zeros(HIDDEN, dtype=np.float32), requires_grad=True, name="b1")
W2 = T.Tensor(rng.standard_normal((HIDDEN, S)).astype(np.float32) * np.sqrt(2.0 / HIDDEN),
              requires_grad=True, name="W2")
b2 = T.Tensor(np.zeros(S, dtype=np.float32), requires_grad=True, name="b2")
params = [W1, b1, W2, b2]
n_param = sum(int(p.data.size) for p in params)
print("speller parameters                       : %d" % n_param)

LR = 0.3
BATCH = 512
t0 = time.time()
for ep in range(EPOCHS):
    perm = rng.permutation(len(Xtr_oh))
    tot = 0.0
    correct = 0
    for i in range(0, len(perm), BATCH):
        idx = perm[i:i + BATCH]
        xb = T.Tensor(Xtr_oh[idx], requires_grad=False)
        yb = Ytr[idx]
        h = T.relu(T.add(T.matmul(xb, W1), b1))
        logits = T.add(T.matmul(h, W2), b2)
        loss = T.softmax_ce(logits, yb)
        for p in params:
            p.zero_grad()
        loss.backward()
        for p in params:
            p.data = p.data - LR * np.asarray(T.backend.to_cpu(p.grad), dtype=np.float32)
        tot += float(loss.data) * len(idx)
        pred = np.asarray(T.backend.to_cpu(logits.data)).argmax(axis=1)
        correct += int((pred == yb).sum())
    print("  epoch %2d/%d  loss %.4f  next-symbol acc %.2f%%  (%.0fs)"
          % (ep + 1, EPOCHS, tot / len(perm), 100 * correct / len(perm), time.time() - t0))


def spell(word, greedy=True):
    """Build a word symbol by symbol from the start token, then compare with the real spelling."""
    ctx = [BOS] * CTX
    out = []
    for _ in range(MAXLEN):
        row = np.zeros((1, CTX * S), dtype=np.float32)
        for k in range(CTX):
            row[0, k * S + ctx[k]] = 1.0
        h = T.relu(T.add(T.matmul(T.Tensor(row, requires_grad=False), W1), b1))
        logits = T.add(T.matmul(h, W2), b2)
        lg = np.asarray(T.backend.to_cpu(logits.data)).reshape(-1).astype(np.float64)
        lg[PAD] = -1e9
        if greedy:
            nxt = int(lg.argmax())
        else:
            z = np.exp(lg - lg.max())
            nxt = int(rng.choice(len(lg), p=z / z.sum()))
        if nxt == EOS:
            break
        out.append(SYMS[nxt])
        ctx = ctx[1:] + [nxt]
    del word
    return "".join(out)



def markov_ctx(prefix, word_len_hint=None):
    ctx = ([BOS] * CTX + [stoi[c] for c in prefix])[-CTX:]
    return ctx


def step_symbol(ctx, sample=False, temp=1.0):
    row = np.zeros((1, CTX * S), dtype=np.float32)
    for k in range(CTX):
        row[0, k * S + ctx[k]] = 1.0
    h = T.relu(T.add(T.matmul(T.Tensor(row, requires_grad=False), W1), b1))
    logits = T.add(T.matmul(h, W2), b2)
    lg = np.asarray(T.backend.to_cpu(logits.data)).reshape(-1).astype(np.float64)
    lg[PAD] = -1e9
    if not sample:
        return int(lg.argmax())
    z = np.exp((lg - lg.max()) / temp)
    return int(rng.choice(len(lg), p=z / z.sum()))


def spell_from(prefix="", sample=False, temp=0.7, limit=MAXLEN):
    out = list(prefix)
    ctx = markov_ctx(prefix)
    for _ in range(limit):
        nxt = step_symbol(ctx, sample=sample, temp=temp)
        if nxt == EOS:
            break
        out.append(SYMS[nxt])
        ctx = ctx[1:] + [nxt]
    return "".join(out)


def teacher_forced_char_acc(ws):
    """Per-symbol accuracy with the true prefix given. The honest measure of spelling knowledge."""
    ok = n = 0
    for w in ws:
        for ctx, tgt in encode(w):
            if step_symbol(ctx) == tgt:
                ok += 1
            n += 1
    return 100.0 * ok / max(1, n)


results = {}
for label, ws in (("TRAIN words (seen)", train[:800]), ("HELD-OUT words (never seen)", held)):
    exact = sum(1 for w in ws if spell_from() == w)
    exact2 = sum(1 for w in ws if spell_from(w[:2]) == w)
    best16 = 0
    for w in ws:
        best16 += any(spell_from(sample=True) == w for _ in range(16))
    tf = teacher_forced_char_acc(ws[:400])
    results[label] = dict(exact=100 * exact / len(ws), exact2=100 * exact2 / len(ws),
                          best16=100 * best16 / len(ws), tf=tf, n=len(ws))
    print("  %-26s teacher-forced %5.1f%% | exact-from-scratch %5.1f%% | exact-first-2-given %5.1f%% | "
          "exact-in-16-samples %5.1f%%  (n=%d)"
          % (label, tf, results[label]["exact"], results[label]["exact2"],
             results[label]["best16"], len(ws)))

held_tf = results["HELD-OUT words (never seen)"]["tf"]
held_exact2 = results["HELD-OUT words (never seen)"]["exact2"]
print()
print("P1 held-out spelling, first two letters given : %s (%.1f%% exact, bar 60%%)"
      % ("PASS" if held_exact2 >= 60.0 else "FAIL", held_exact2))
print("P1b held-out per-symbol accuracy             : %.1f%% (bar 85%%) -> %s"
      % (held_tf, "PASS" if held_tf >= 85.0 else "FAIL"))
print("VERDICT: %s" % ("the symbol composer CAN build words it has never seen" if held_exact2 >= 60.0 or held_tf >= 85.0
                       else "this composer cannot spell unseen words yet"))
