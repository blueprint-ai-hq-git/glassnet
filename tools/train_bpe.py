"""Byte-level BPE, written from scratch on our own corpus.

Why: 32% of ordinary out-of-domain words are unrepresentable by our word-level vocabulary and there is no mechanism to spell them. A byte-level BPE has no such
failure mode - every string is bytes - so the gap closes by construction rather than by hoping the vocabulary covered enough words.

Algorithm (classic, with incremental statistics so it finishes in seconds rather than hours):
  - every unique whitespace token becomes a list of byte ids, weighted by its corpus frequency
  - pair counts are kept per unique word; each iteration merges the most frequent pair, and only the words containing that pair are rewritten
  - final vocabulary = 256 byte ids + merge rules; encoding is a longest-match merge application
"""
import json, collections, argparse

ap = argparse.ArgumentParser()
ap.add_argument("--in", dest="inp", default="data/models/bpe_train.txt")
ap.add_argument("--merges", type=int, default=8000)
ap.add_argument("--out", default="data/models/bpe_16k.json")
ap.add_argument("--min-freq", type=int, default=2)
a = ap.parse_args()

text = open(a.inp).read()
words = text.split()
freq = collections.Counter(words)
uniq = [(w, c) for w, c in freq.items() if c >= a.min_freq]
print("tokens %d | unique %d | unique with freq>=%d: %d (%.1f%% of tokens covered)" % (
    len(words), len(freq), a.min_freq, len(uniq), 100.0 * sum(c for _, c in uniq) / len(words)))

symbols = [[int(b) for b in w.encode("utf-8")] for w, _ in uniq]
counts = [c for _, c in uniq]
pair_counts = collections.Counter()
pair_words = collections.defaultdict(set)
for i, sym in enumerate(symbols):
    for j in range(len(sym) - 1):
        p = (sym[j], sym[j + 1])
        pair_counts[p] += counts[i]
        pair_words[p].add(i)

next_id = 256
merges = []
for step in range(a.merges):
    if not pair_counts:
        break
    best = max(pair_counts.items(), key=lambda kv: (kv[1], kv[0]))
    pair, cnt = best
    if cnt < 2:
        break
    new_id = next_id
    next_id += 1
    merges.append([pair[0], pair[1], new_id, cnt])
    affected = list(pair_words.pop(pair, set()))
    for i in affected:
        sym = symbols[i]
        out, k = [], 0
        while k < len(sym):
            if k < len(sym) - 1 and sym[k] == pair[0] and sym[k + 1] == pair[1]:
                out.append(new_id); k += 2
            else:
                out.append(sym[k]); k += 1
        old_pairs = set()
        for j in range(len(sym) - 1):
            old_pairs.add((sym[j], sym[j + 1]))
        new_pairs = set()
        for j in range(len(out) - 1):
            new_pairs.add((out[j], out[j + 1]))
        for p in old_pairs - new_pairs:
            pair_counts[p] -= counts[i]
            if pair_counts[p] <= 0:
                pair_counts.pop(p, None)
                pair_words.pop(p, None)
        for p in new_pairs - old_pairs:
            pair_counts[p] += counts[i]
            pair_words[p].add(i)
        symbols[i] = out
    pair_counts.pop(pair, None)

print("merges learned: %d | final vocab size: %d" % (len(merges), 256 + len(merges)))
json.dump({"type": "byte_bpe", "n_merges": len(merges), "merges": merges,
           "note": "trained from scratch on our own train split; byte fallback means no text is unrepresentable"},
          open(a.out, "w"))
print("wrote", a.out)
