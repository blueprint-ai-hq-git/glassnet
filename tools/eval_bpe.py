import os
"""What does our own BPE actually fix? Measured on the same held-out text the word-level number came from."""
import json, collections

P = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
B = json.load(open(P + "/data/models/bpe_16k.json"))
ranks = {}
for i, (x, y, new, cnt) in enumerate(B["merges"]):
    ranks[(x, y)] = (i, new)

def encode_word(w):
    sym = [int(b) for b in w.encode("utf-8")]
    if len(sym) < 2:
        return sym
    while True:
        best = None
        for j in range(len(sym) - 1):
            r = ranks.get((sym[j], sym[j + 1]))
            if r is not None and (best is None or r[0] < best[0]):
                best = (r[0], j, r[1])
        if best is None:
            return sym
        _, j, new = best
        sym = sym[:j] + [new] + sym[j + 2:]

def encode(text):
    out = []
    for w in text.split():
        out.extend(encode_word(w))
    return out

val = open(P + "/data/models/val_text.txt").read()
toks = val.split()
chars = sum(len(t) for t in toks)
bpe = encode(val)
print("held-out text: %d word-tokens, %d characters" % (len(toks), chars))
print("word-level  : %d positions (%.3f chars/token)" % (len(toks), chars / len(toks)))
print("our BPE     : %d positions (%.3f chars/token)  -> %.1f%% FEWER positions for the same text" % (
    len(bpe), chars / len(bpe), 100.0 * (1 - len(bpe) / len(toks))))
print("vocab: word-level 12,002 | our BPE %d (256 bytes + %d merges)" % (256 + B["n_merges"], B["n_merges"]))
probe = "bitcoin quantum zurich kolkata photosynthesis mitochondria transformer tokenizer embedding numpy pytorch gradient backpropagation tensorflow llamacpp ok buddy pls thx asap btw imo tbh".split()
oov = [w for w in probe if len(encode_word(w)) == 0]
print("probe words unrepresentable by BPE: %d of %d (byte fallback: every string is encodable)" % (len(oov), len(probe)))
pieces = collections.Counter()
for w in probe[:8]:
    pieces[w] = encode_word(w)
print("example segmentations:", {w: len(v) for w, v in pieces.items()})
print("RESULT chars per token, our BPE: %.4f (word-level was 4.0194)" % (chars / len(bpe)))
