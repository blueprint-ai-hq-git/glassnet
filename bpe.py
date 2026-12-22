#!/usr/bin/env python3
"""bpe.py - OUR OWN byte-pair-encoding tokenizer, trained from scratch on OUR chat corpus.
No pretrained vocabularies, no tokenizers library, no outside training code.
Vocab layout: 6 special ids first, then BPE merges. bos/pad/eos reuse <eos> semantics where safe."""
import json
import os
import re
from collections import Counter

SPECIALS = ["<pad>", "<bos>", "<eos>", "<user>", "<assistant>", "<system>"]
END_OF_WORD = "</w>"


def train_bpe(text, vocab_size=4096, max_words=800000, progress=True):
    """Word-frequency BPE with INCREMENTAL pair-count updates (only words containing the merged
    pair are rescanned) - the naive version is O(merges x corpus) and would run for an hour."""
    words = re.findall(r"\S+", text)[:max_words]
    freq = Counter(words)
    seqs = {tuple(w) + (END_OF_WORD,): c for w, c in freq.items()}
    items = list(seqs.items())
    toks = [list(s) for s, _ in items]
    fqs = [c for _, c in items]
    pair_count = Counter()
    pair_words = {}
    for wi, t in enumerate(toks):
        for i in range(len(t) - 1):
            p = (t[i], t[i + 1])
            pair_count[p] += fqs[wi]
            pair_words.setdefault(p, set()).add(wi)
    merges = []
    for it in range(vocab_size - len(SPECIALS) - 128):
        if not pair_count:
            break
        best, _ = pair_count.most_common(1)[0]
        merges.append(best)
        merged_str = best[0] + best[1]
        for wi in list(pair_words.get(best, ())):
            t, f = toks[wi], fqs[wi]
            if best not in zip(t, t[1:]):
                continue
            for i in range(len(t) - 1):           # remove this word's old pair votes
                pair_count[(t[i], t[i + 1])] -= f
            out, i = [], 0
            while i < len(t):
                if i < len(t) - 1 and (t[i], t[i + 1]) == best:
                    out.append(merged_str); i += 2
                else:
                    out.append(t[i]); i += 1
            toks[wi] = out
            for i in range(len(out) - 1):         # re-add with the merge applied
                p = (out[i], out[i + 1])
                pair_count[p] += f
                pair_words.setdefault(p, set()).add(wi)
        pair_count.pop(best, None)
        pair_words.pop(best, None)
        pair_count = Counter({p: c for p, c in pair_count.items() if c > 0})
        if progress and it % 400 == 0:
            print("  bpe merge %d: %s (%d pairs left)" % (it, best, len(pair_count)))
    return merges


def build_tokenizer(text, vocab_size=4096):
    merges = train_bpe(text, vocab_size)
    vocab = list(SPECIALS)
    chars = sorted({c for m in merges for c in m} | set("".join(SPECIALS)))
    vocab += [c for c in chars if c not in vocab]
    for m in merges:
        vocab.append("".join(m))
    return {"specials": SPECIALS, "merges": [list(m) for m in merges], "vocab": vocab,
            "vocab_size": len(vocab)}


class BPETokenizer:
    def __init__(self, meta):
        self.specials = meta["specials"]
        self.vocab = meta["vocab"]
        self.stoi = {t: i for i, t in enumerate(self.vocab)}
        self.ranks = {tuple(m): r for r, m in enumerate(meta["merges"])}

    @classmethod
    def load(cls, path):
        return cls(json.load(open(path)))

    def encode_word(self, w):
        s = list(w) + [END_OF_WORD]
        while len(s) > 1:
            best, bi = None, None
            for i in range(len(s) - 1):
                r = self.ranks.get((s[i], s[i + 1]))
                if r is not None and (best is None or r < best):
                    best, bi = r, i
            if best is None:
                break
            s[bi:bi + 2] = [s[bi] + s[bi + 1]]
        return s

    def encode(self, text, add_bos=True):
        ids = [self.stoi["<bos>"]] if add_bos else []
        # FIX 2026-12-22: <eos> was NOT in the split pattern (specials[3:] skipped it),
        # so text containing '<eos>' tokenised into chars and the model could never
        # learn token id 2 (stop). Include eos..system (specials[2:]).
        pat = "(" + "|".join(re.escape(s) for s in self.specials[2:]) + ")"
        for part in re.split(pat, text):
            if part in self.specials:
                ids.append(self.stoi[part])
                continue
            for w in re.findall(r"\S+", part):
                for piece in self.encode_word(w):
                    i = self.stoi.get(piece)
                    if i is not None:
                        ids.append(i)
        return ids

    def decode(self, ids):
        out = []
        for i in ids:
            t = self.vocab[i] if 0 <= i < len(self.vocab) else ""
            if t in self.specials:
                out.append("\n" + t + ": " if t in ("<user>", "<assistant>") else "")
            else:
                out.append(t.replace(END_OF_WORD, " "))
        return "".join(out)

    def save(self, path):
        json.dump({"specials": self.specials, "merges": [list(m) for m in self.ranks],
                   "vocab": self.vocab, "vocab_size": len(self.vocab)}, open(path, "w"))


if __name__ == "__main__":
    import sys
    meta = build_tokenizer(open(sys.argv[1], encoding="utf-8", errors="ignore").read())
    BPETokenizer(meta).save(sys.argv[2])
    print("vocab_size", len(meta["vocab"]))
