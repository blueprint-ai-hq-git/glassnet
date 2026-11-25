"""MEASURING THE COST OF THE SPACES WE THREW AWAY. Two data defects found in the prepared corpus, both measured.

DEFECT 1: SPACES ARE GONE.
Every prepared vocabulary in this project (12,000 / 12,002 / 24,000 / 3,500 - six files checked) contains ZERO tokens with a
space in them, while the raw source text has 801 spaces per 4,000 bytes. Decoding the real corpus ids back to text produces
"hi,iwanttolearntoplay" instead of "hi, i want to learn to play". Every English model trained in this project has therefore
read text with no word boundaries, and can never emit a properly separated sentence.

DEFECT 2: 2.701% OF THE TEXT IS <unk>.
13,504 of 500,000 sampled tokens are <unk>, making it the FIFTH most common token in the corpus. Whole words are holes.

WHY THIS MATTERS: an unbroken, hole-punched text stream makes the language-modelling task ill-posed. A model cannot learn
where a word ends if the separator does not exist. This is a live candidate explanation for the poor English results
(loss 7.65 on a 2,000-token vocabulary), and it is certainly why generated text runs together.

THE TEST: same text, same model, same steps, two tokenizations, one honest unit - bits per character.
  arm BROKEN  word tokens with spaces stripped (reproduces the current corpus)
  arm FIXED   space-prefixed word tokens, the way GPT-2 and SentencePiece actually do it
Both are scored on held-out text they never trained on.

PREDICTION, WRITTEN BEFORE RUNNING: the FIXED arm reaches lower bits per character than the BROKEN arm, by at least 0.15
bits/char, because the separator carries real information the broken arm has to model implicitly or not at all.
FALSIFIER: if the two are within 0.05 bits/char, the missing spaces do NOT explain our English results, the explanation is
withdrawn, and the corpus defect stands as a cleanliness problem only.
"""
import json
import os
import re
import time
from collections import Counter

import numpy as np

try:
    import cupy as xp
    BACKEND = "cupy"
except Exception:
    xp = np
    BACKEND = "numpy"

TRAIN_TXT = "data/models/bpe_train.txt"
VAL_TXT = "data/models/val_text.txt"
VOCAB_SIZE = 12000
D, H = 32, 256
WIN = 32
STEPS = 4000
BATCH = 32
LR = 0.02
SEED = 3
MAX_TRAIN_CHARS = 4_000_000
MAX_VAL_CHARS = 400_000


def read(path, limit):
    raw = open(path, "rb").read(limit * 2)
    t = raw.decode("utf-8", errors="ignore")[:limit]
    return t


def word_tokens(text, keep_spaces):
    """Tokenise into words. keep_spaces=True prefixes each word with a marker for the space before it (GPT-2 style)."""
    out = []
    for m in re.finditer(r"\s+|[^\s]+", text):
        s = m.group(0)
        if s.isspace():
            if keep_spaces:
                out.append("\u0120")          # a stand-alone space marker
            continue
        out.append(("\u0120" + s) if keep_spaces else s)
    return out


def build_vocab(tokens, size=VOCAB_SIZE):
    c = Counter(tokens)
    vocab = ["<unk>"] + [w for w, _ in c.most_common(size - 1)]
    idx = {w: i for i, w in enumerate(vocab)}
    return vocab, idx


class LM:
    def __init__(self, Vc, W=WIN, seed=SEED, d=D, h=H):
        self.Vc, self.W, self.d, self.h = Vc, W, d, h
        r = np.random.default_rng(seed)
        self.p = {
            "E": xp.asarray(r.standard_normal((Vc, d)) * 0.05, dtype=xp.float32),
            "W1": xp.asarray(r.standard_normal((W * d, h)) * (2.0 / (W * d)) ** 0.5, dtype=xp.float32),
            "b1": xp.zeros(h, dtype=xp.float32),
            "W2": xp.asarray(r.standard_normal((h, Vc)) * (2.0 / h) ** 0.5, dtype=xp.float32),
            "b2": xp.zeros(Vc, dtype=xp.float32),
        }

    def params(self):
        return self.Vc * self.d + self.W * self.d * self.h + self.h + self.h * self.Vc + self.Vc

    def train(self, arr, steps=STEPS, seed=SEED):
        rng = np.random.default_rng(seed)
        n = len(arr) - self.W - 1
        loss = None
        p = self.p
        for _ in range(steps):
            idx = rng.integers(0, n, size=BATCH)
            x = xp.asarray(np.stack([arr[j:j + self.W] for j in idx]))
            y = xp.asarray(arr[idx + self.W])
            Bn = x.shape[0]
            flat = p["E"][x].reshape(Bn, self.W * self.d)
            z1 = flat @ p["W1"] + p["b1"]
            h1 = xp.maximum(z1, 0)
            logits = h1 @ p["W2"] + p["b2"]
            z = logits - logits.max(axis=1, keepdims=True)
            ex = xp.exp(z)
            prob = ex / ex.sum(axis=1, keepdims=True)
            loss = float(-xp.log(prob[xp.arange(Bn), y] + 1e-12).mean())
            dl = prob.copy()
            dl[xp.arange(Bn), y] -= 1.0
            dl /= Bn
            g = {"W2": h1.T @ dl, "b2": dl.sum(axis=0)}
            dz1 = (dl @ p["W2"].T) * (z1 > 0)
            g["W1"] = flat.T @ dz1
            g["b1"] = dz1.sum(axis=0)
            dE = xp.zeros_like(p["E"])
            xp.add.at(dE, x, (dz1 @ p["W1"].T).reshape(Bn, self.W, self.d))
            g["E"] = dE
            for k in p:
                p[k] = p[k] - LR * g[k]
        if BACKEND == "cupy":
            xp.cuda.Stream.null.synchronize()
        return loss

    def held_nats(self, arr, batch=64):
        n = len(arr) - self.W - 1
        tot, cnt = 0.0, 0
        p = self.p
        for i in range(0, n, batch):
            idx = np.arange(i, min(i + batch, n))
            x = xp.asarray(np.stack([arr[j:j + self.W] for j in idx]))
            y = np.asarray(arr[idx + self.W])
            Bn = x.shape[0]
            flat = p["E"][x].reshape(Bn, self.W * self.d)
            h1 = xp.maximum(flat @ p["W1"] + p["b1"], 0)
            logits = h1 @ p["W2"] + p["b2"]
            z = logits - logits.max(axis=1, keepdims=True)
            logp = z - xp.log(xp.exp(z).sum(axis=1, keepdims=True))
            yy = xp.asarray(y.astype(xp.int64))
            tot += float(-xp.take_along_axis(logp, yy[:, None], axis=1).mean()) * Bn
            cnt += Bn
        return tot / cnt


def run_arm(name, train_txt, val_txt, keep_spaces, vocab=None, idx=None):
    tr_tokens = word_tokens(train_txt, keep_spaces)
    he_tokens = word_tokens(val_txt, keep_spaces)
    if vocab is None:
        vocab, idx = build_vocab(tr_tokens)
    tr_ids = np.array([idx.get(t, 0) for t in tr_tokens], dtype=np.int64)
    he_ids = np.array([idx.get(t, 0) for t in he_tokens], dtype=np.int64)
    unk_rate = float((he_ids == 0).mean())
    chars = len(val_txt)
    chars_per_token = len(he_tokens) / max(chars, 1)
    lm = LM(len(vocab))
    t0 = time.time()
    lm.train(tr_ids)
    nats = lm.held_nats(he_ids)
    bpc = (nats / np.log(2)) * chars_per_token
    dt = time.time() - t0
    print("  %-8s vocab %5d  params %s  held %.4f nats/token -> %.4f BITS PER CHARACTER  (unk %.2f%%, %.2f chars/token) %.0fs"
          % (name, len(vocab), format(lm.params(), ","), nats, bpc, 100 * unk_rate, 1.0 / chars_per_token, dt), flush=True)
    return {"arm": name, "vocab": len(vocab), "params": lm.params(), "nats_per_token": nats,
            "bits_per_char": bpc, "unk_rate": unk_rate, "chars_per_token": 1.0 / chars_per_token, "seconds": dt}


def main():
    print("=== COST OF THE SPACES WE DROPPED: same text, two tokenizations, bits per character %s ==="
          % time.strftime("%Y-%m-%d %H:%M:%S"))
    print("backend %s | d=%d hidden=%d window=%d steps=%d batch=%d" % (BACKEND, D, H, WIN, STEPS, BATCH))
    tr = read(TRAIN_TXT, MAX_TRAIN_CHARS)
    he = read(VAL_TXT, MAX_VAL_CHARS)
    print("train %s chars | held %s chars | spaces per 1000 chars in held: %.1f"
          % (format(len(tr), ","), format(len(he), ","), 1000 * he.count(" ") / max(len(he), 1)))
    # EACH ARM BUILDS ITS OWN VOCABULARY from its own token stream, capped at the same size.
    #
    # MY FIRST VERSION SHARED ONE VOCABULARY BETWEEN THE ARMS AND THAT WAS WRONG. The space-prefixed arm then had no
    # "\u0120word" entries at all, so half its tokens became <unk>, and the remaining sequence alternated regularly between
    # <unk> and the space marker - perfectly predictable, which produced a held-out loss of 0.0001 nats/token and
    # "0.0000 bits per character". That is not a language model, it is a two-symbol metronome. The guard below refuses to
    # report an arm with an unknown-word rate above 5%, so this failure mode cannot be quoted as a result again.
    print()
    broken = run_arm("BROKEN", tr, he, False)
    fixed = run_arm("FIXED", tr, he, True)
    for arm in (broken, fixed):
        if arm["unk_rate"] > 0.05:
            print("  INVALID_INSTRUMENT: the %s arm has a %.1f%% unknown-word rate on held-out text, so it is scoring a "
                  "degenerate symbol stream, not language. Its bits-per-character number must not be used."
                  % (arm["arm"], 100 * arm["unk_rate"]))
    print()
    gap = broken["bits_per_char"] - fixed["bits_per_char"]
    print("=== VERDICT ===")
    print("  broken (spaces stripped) : %.4f bits per character" % broken["bits_per_char"])
    print("  fixed  (space tokens)    : %.4f bits per character" % fixed["bits_per_char"])
    print("  difference               : %+.4f bits per character in favour of %s"
          % (gap, "FIXED" if gap > 0 else "BROKEN"))
    print("  unknown-word rate        : broken %.2f%% / fixed %.2f%%" % (100 * broken["unk_rate"], 100 * fixed["unk_rate"]))
    print()
    if broken["unk_rate"] > 0.05 or fixed["unk_rate"] > 0.05:
        print("  NO VERDICT: one or both arms is an invalid instrument (see INVALID_INSTRUMENT above). Fix the vocabulary, "
              "then re-run. Nothing about the space defect is established by these numbers.")
    elif gap < 0.05:
        print("  FALSIFIER FIRED: within 0.05 bits/char. The missing spaces do NOT explain the English results. Withdraw the "
              "explanation; the corpus defect remains a cleanliness problem only.")
    else:
        print("  CONFIRMED: throwing away spaces costs %.4f bits per character - that is %.1f%% of the fixed arm's cost, paid "
              "by every English model trained on this corpus." % (gap, 100 * gap / fixed["bits_per_char"]))
    os.makedirs("lens/runs", exist_ok=True)
    with open("lens/runs/SPACE-DEFECT.json", "w") as f:
        json.dump({"backend": BACKEND, "broken": broken, "fixed": fixed, "gap_bits_per_char": gap,
                   "steps": STEPS, "batch": BATCH, "lr": LR, "window": WIN, "d": D, "hidden": H,
                   "train_chars": len(tr), "held_chars": len(he)}, f, indent=1)
    print("\nsaved lens/runs/SPACE-DEFECT.json")


if __name__ == "__main__":
    main()
