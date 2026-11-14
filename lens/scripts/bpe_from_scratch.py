"""Byte-level BPE from scratch, fast enough for a real corpus.

WHY THIS SHAPE
The word vocabulary has two measured defects (docs/history/VOCAB-IS-A-CAP.md): `<unk>` is the model's FIRST choice on
13.73% of positions against a true unknown rate of 5.93%, and 5.93% of all training tokens ARE `<unk>`, so the exact
word is destroyed. A bigger word list cannot fix that: a 1M-word list needs 1M x 512 = 512M embedding parameters.

Byte-level BPE fixes it at the vocabulary size we already pay for:
  * the base alphabet is the 256 possible byte values, so nothing is unrepresentable - any word, identifier, script,
    emoji or punctuation;
  * merges are learned from OUR OWN text, so "the" is one token and "tokenization" is a few pieces;
  * code splits the way code is written ("get_user_name" -> get, _, user, _, name);
  * there is no `<unk>` symbol at all, by construction.

WHY IT IS FAST (the first version was not, and it blew a 300 s timeout)
  1. text is pre-split into word-sized chunks and identical chunks are counted once (frequencies), instead of working
     over 294M raw bytes;
  2. all unique chunks are laid out in ONE symbol array separated by a sentinel, so pair counting and merging are
     single numpy passes rather than Python loops;
  3. the same greedy non-overlapping merge selection is done with a run/parity trick, not a per-position loop.

THE ALGORITHM
  1. vocabulary = the 256 single bytes; corpus = words, each a short sequence of byte ids.
  2. count every adjacent pair across all words (weighted by word frequency); glue the most frequent pair into a new
     symbol; repeat until the vocabulary reaches the requested size.
  3. encode new text by applying merges in the order they were learned (lowest rank first).

Run:
    python3 lens/scripts/bpe_from_scratch.py --train data/bpe/sample.txt --vocab 12000 --out data/bpe/bpe_v12000.json
"""
import argparse
import json
import os
import re
import sys
import time
from collections import Counter

import numpy as np

# Whitespace attaches to the FOLLOWING chunk, which is what lets merges learn " the" and "\n\n#". The first version
# made whitespace its own chunk, so no merge could ever contain a leading space: the 12,000-entry vocabulary then
# needed 1.63 bytes/token where the word list needed 3.20, i.e. 1.96x more tokens for the same text. Attaching the
# space is the single biggest efficiency lever in a byte-level tokeniser.
PRETOKEN = re.compile(rb"\s*[A-Za-z']+|\s*[0-9]+|\s+[^\sA-Za-z0-9]|\s+|[^\sA-Za-z0-9]|[A-Za-z']|[0-9]", re.S)
SENTINEL = -1


def pretokenize(data):
    return PRETOKEN.findall(data)


def word_counts(data):
    """Unique chunks with frequencies. `\n` and spaces are their own chunks, so merges never cross a word."""
    return Counter(pretokenize(data))


def train_bpe(data, vocab_size, log=print, max_rounds=None):
    counts = word_counts(data)
    words = list(counts.keys())
    freqs = np.asarray([counts[w] for w in words], dtype=np.int64)
    log("  %d unique chunks, %d total" % (len(words), int(freqs.sum())))

    # one flat symbol array with a SENTINEL after every word, so a pair can never span two words. The first
    # version joined the words directly and the winning "pair" was a space plus the next word's first letter:
    # it was counted with the space chunk's frequency, inflated out of all proportion, and then correctly thrown
    # away by the inside-one-word filter, which left nothing to merge and the trainer quit on round one with
    # zero merges. The sentinel is what makes the pair counts mean what they say.
    lens = np.asarray([len(w) for w in words], dtype=np.int64)
    total = int(lens.sum()) + len(words)
    flat = np.empty(total, dtype=np.int32)
    word_of = np.empty(total, dtype=np.int64)
    p = 0
    for wi, w in enumerate(words):
        n = len(w)
        flat[p:p + n] = np.frombuffer(w, dtype=np.uint8).astype(np.int32)
        word_of[p:p + n] = wi
        p += n
        flat[p] = SENTINEL
        word_of[p] = -1
        p += 1

    merges = []
    vocab = [bytes([i]) for i in range(256)]
    n_merges = vocab_size - 256
    t0 = time.time()
    for m in range(n_merges):
        if len(flat) < 2:
            break
        V = 256 + m
        valid = (flat[:-1] != SENTINEL) & (flat[1:] != SENTINEL)
        keys = flat[:-1].astype(np.int64) * V + flat[1:].astype(np.int64)
        keys = np.where(valid, keys, -1)
        uniq, inv = np.unique(keys[valid], return_inverse=True)
        if len(uniq) == 0:
            break
        # frequency-weighted counts: weight each occurrence by the frequency of its word
        wts = freqs[word_of[:-1]][valid]
        cnts = np.bincount(inv, weights=wts, minlength=len(uniq))
        bi = int(cnts.argmax())
        best_key = int(uniq[bi])
        best_cnt = int(cnts[bi])
        if best_cnt < 2:
            break
        a, b = divmod(best_key, V)
        new_id = V
        # merge every occurrence of the winning pair, left to right, non-overlapping
        match = np.zeros(flat.shape[0] - 1, dtype=bool)
        match[valid] = (keys[valid] == best_key)
        pos = np.where(match)[0]
        # keep only positions inside one word, then every other one so merges cannot overlap
        if len(pos):
            pos = pos[word_of[pos] == word_of[pos + 1]]
        if len(pos):
            diff = np.diff(pos) > 1
            first_of_run = np.concatenate([[True], diff])
            run_start_idx = np.maximum.accumulate(np.where(first_of_run, np.arange(len(pos)), 0))
            keep = ((np.arange(len(pos)) - run_start_idx) % 2) == 0
            keep_pos = pos[keep]
        else:
            keep_pos = pos
        if len(keep_pos) == 0:
            break
        out = flat.copy()
        out[keep_pos] = new_id
        drop = np.zeros(flat.shape[0], dtype=bool)
        drop[keep_pos + 1] = True
        flat = out[~drop]
        word_of = word_of[~drop]
        merges.append((a, b))
        vocab.append(vocab[a] + vocab[b])
        if (m + 1) % 500 == 0 or m < 3:
            log("  merge %5d/%d  %r + %r (freq %d) -> %r   [%d symbols, %.0fs]"
                % (m + 1, n_merges, vocab[a], vocab[b], best_cnt, vocab[new_id], len(flat), time.time() - t0))
        if max_rounds and (m + 1) >= max_rounds:
            break
    log("  learned %d merges -> vocabulary %d entries in %.0fs" % (len(merges), 256 + len(merges), time.time() - t0))
    return merges, vocab


def build_ranks(merges):
    return {(a, b): i for i, (a, b) in enumerate(merges)}


def encode(data, merges, ranks=None):
    """Apply the learned merges inside each word chunk. Linear per chunk, no repeated full scans."""
    ranks = ranks if ranks is not None else build_ranks(merges)
    out = []
    for chunk in pretokenize(data):
        ids = list(chunk)
        changed = True
        while changed and len(ids) > 1:
            changed = False
            best_rank = None
            best_pos = -1
            for i in range(len(ids) - 1):
                r = ranks.get((ids[i], ids[i + 1]))
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank = r
                    best_pos = i
            if best_pos >= 0:
                ids[best_pos:best_pos + 2] = [256 + best_rank]
                changed = True
        out.extend(ids)
    return out


def decode(ids, vocab):
    return b"".join(vocab[i] for i in ids)


def save(path, merges, vocab, meta=None):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    json.dump({"merges": merges, "meta": meta or {}}, open(path, "w"))
    return path


def load(path):
    d = json.load(open(path))
    merges = [tuple(m) for m in d["merges"]]
    vocab = [bytes([i]) for i in range(256)]
    for a, b in merges:
        vocab.append(vocab[a] + vocab[b])
    return merges, vocab, d.get("meta", {})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--vocab", type=int, default=12000)
    ap.add_argument("--max-bytes", type=int, default=12_000_000)
    ap.add_argument("--out", default="data/bpe/bpe_v12000.json")
    a = ap.parse_args()
    raw = open(a.train, "rb").read(a.max_bytes)
    print("training bytes: %d from %s" % (len(raw), a.train))
    merges, vocab = train_bpe(raw, a.vocab)
    save(a.out, merges, vocab, {"train_file": a.train, "train_bytes": len(raw), "vocab": len(vocab)})
    print("saved %s (%d entries)" % (a.out, len(vocab)))
