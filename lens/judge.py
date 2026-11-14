"""The DATA JUDGE: a small model that scores a training window as good or bad.

Why it exists: the corpus is 294M tokens of mixed chat, and nothing in the pipeline currently refuses bad data. A judge
that cannot be trusted is worse than none, so this one is trained against corruptions of our own corpus and graded on
held-out CONVERSATIONS it never saw, with both a detection gate and a false-alarm gate.

Every feature is a number a person can recompute by hand from the token ids. No hidden heuristics.
"""
import json
import numpy as np

SYMBOLS = set('!"#$%&\'()*+,-./:;<=>?@[\\]^_`{|}~')
CHAT_START = "<|im_start|>"
CHAT_END = "<|im_end|>"


def load_vocab(path):
    with open(path, "r", encoding="utf-8") as f:
        v = json.load(f)
    if isinstance(v, dict):
        itos = [None] * (max(v.values()) + 1)
        for tok, i in v.items():
            itos[int(i)] = tok
    else:
        itos = list(v)
    return itos


def _entropy(counts, total):
    if total <= 0:
        return 0.0
    p = counts / total
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def bigram_table(clean_windows, vocab_size):
    """Counts of adjacent token pairs in CLEAN training windows only.

    Added after the first judge passed detection (AUC 0.922, false alarm 1.25%) but caught only 1.0% of SHUFFLED text:
    every feature was a bag-of-tokens statistic, so destroying word order left them unchanged. Order has to be measured
    with something that looks at order.
    """
    counts = {}
    for w in clean_windows:
        for i in range(len(w) - 1):
            k = (int(w[i]), int(w[i + 1]))
            counts[k] = counts.get(k, 0) + 1
    total = sum(counts.values()) or 1
    return counts, total


def features(ids2d, itos, unk_id, big=None):
    """One row per window. Columns, in order (12 without a bigram table, 15 with one):"""
    ncol = 12 if big is None else 15
    F = np.zeros((len(ids2d), ncol), dtype=np.float32)
    for r, w in enumerate(ids2d):
        toks = [itos[i] if 0 <= i < len(itos) and itos[i] is not None else "" for i in w]
        L = max(len(toks), 1)
        uniq, counts = np.unique(np.asarray(w), return_counts=True)
        F[r, 0] = float((np.asarray(w) == unk_id).mean())                                  # unknown-token rate
        F[r, 1] = len(uniq) / L                                                           # distinct-token ratio
        sym = sum(1 for t in toks if t and len(t) == 1 and t in SYMBOLS)
        F[r, 2] = sym / L                                                                 # symbol rate
        dig = sum(1 for t in toks if t and t[0].isdigit())
        F[r, 3] = dig / L                                                                 # digit rate
        F[r, 4] = float(np.mean([len(t) for t in toks])) if toks else 0.0                 # mean token length
        n_s = sum(1 for t in toks if t == CHAT_START)
        n_e = sum(1 for t in toks if t == CHAT_END)
        F[r, 5] = abs(n_s - n_e) / max(n_s + n_e, 1)                                      # tag imbalance
        F[r, 6] = _entropy(counts.astype(np.float64), L) / max(np.log(max(len(uniq), 2)), 1e-9)  # normalised entropy
        run = best = 1
        for i in range(1, L):
            if w[i] == w[i - 1]:
                run += 1
                best = max(best, run)
            else:
                run = 1
        F[r, 7] = best / L                                                                # longest repeat run
        grams = {}
        for i in range(L - 2):
            k = (int(w[i]), int(w[i + 1]), int(w[i + 2]))
            grams[k] = grams.get(k, 0) + 1
        F[r, 8] = (max(grams.values()) / max(len(grams), 1)) if grams else 0.0            # most repeated 3-gram
        F[r, 9] = sum(1 for t in toks if len(t) == 1) / L                                 # single-character rate
        F[r, 10] = float(counts.max()) / L                                                # modal-token share
        F[r, 11] = float(np.median([len(t) for t in toks])) if toks else 0.0             # median token length
        if big is not None:
            counts, total = big
            v = max(len(itos), 2)
            lp, rare = [], 0
            for i in range(L - 1):
                c = counts.get((int(w[i]), int(w[i + 1])), 0)
                lp.append(np.log((c + 1) / (total + v)))
                if c <= 1:
                    rare += 1
            F[r, 12] = float(np.mean(lp)) if lp else 0.0            # mean log-probability of adjacent pairs
            F[r, 13] = rare / max(L - 1, 1)                         # fraction of unseen adjacent pairs
            F[r, 14] = float(np.min(lp)) if lp else 0.0             # worst adjacent pair
    return F


FEATURE_NAMES = ["unknown_rate", "distinct_ratio", "symbol_rate", "digit_rate", "mean_tok_len", "tag_imbalance",
                 "norm_entropy", "longest_run", "top_3gram", "single_char_rate", "modal_share", "median_tok_len",
                 "mean_bigram_logp", "unseen_bigram_rate", "worst_bigram_logp"]


def corrupt(w, rng, vocab_size, unk_id, symbol_ids):
    """Return a damaged copy of one window, with the kind of damage recorded. Every kind is one a real corpus contains."""
    kind = int(rng.integers(0, 5))
    w = w.copy()
    if kind == 0:                                  # soup: random symbols everywhere
        w = rng.choice(symbol_ids, size=len(w))
    elif kind == 1:                                # shuffled: grammar destroyed
        rng.shuffle(w)
    elif kind == 2:                                # degenerate repetition: one token forever
        w[:] = int(w[0])
    elif kind == 3:                                # boilerplate loop: a chunk repeated
        chunk = w[:5].copy()
        for i in range(0, len(w), 5):
            w[i:i + 5] = chunk[:len(w[i:i + 5])]
    else:                                          # unknown-token flood
        mask = rng.random(len(w)) < 0.5
        w[mask] = unk_id
    return w, kind


KINDS = ["symbol soup", "shuffled", "one-token loop", "chunk repeat", "unknown flood"]
