"""Bits per character for OUR shipped model on held-out text, using the checkpoint's own arithmetic.

Why bits per character: our model scores word-level tokens and a reference transformer scores BPE tokens. Perplexity in those units is not comparable;
bits per character is. This scores every token in the file (no masking), which is the same thing a reference perplexity number does, so the two are the
same quantity.

Arithmetic is taken directly from the checkpoint, matching lens/model.py:434:
    x = emb[ids] flattened over the window -> sigmoid(concept.W x + concept.b) -> answer.W h + answer.b
"""
import sys, os, json, numpy as np

P = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
D = P + "/data/chat/prepared_mix_ctrl_honest"
CK = P + "/lens/runs/chat/nodirect1024_wide60_lam1.0_data4m_e12_s0_best.npz"
MAX_TOK = 120000

vocab = json.load(open(D + "/vocab_v12000.json"))          # list: id -> word
w2i = {}
for i, w in enumerate(vocab):
    w2i.setdefault(w, i)
text = open(P + "/data/models/val_text.txt").read()

# tokenise the SAME way our corpus was built: whitespace words, unknown -> whatever id the corpus used for unk
unk = w2i.get("<unk>", 0)
toks = text.split()
ids = np.array([w2i.get(t, unk) for t in toks[:MAX_TOK]], dtype=np.int64)
chars = sum(len(t) for t in toks[:MAX_TOK])

d = np.load(CK, allow_pickle=True)
emb, cW, cb, aW, ab = d["emb"], d["concept.W"], d["concept.b"], d["answer.W"], d["answer.b"]
Dm, V, W = emb.shape[1], emb.shape[0], cW.shape[0] // emb.shape[1]
print("checkpoint: V=%d D=%d window=%d K=%d" % (V, Dm, W, cW.shape[1]))
print("scoring %d word tokens, %d characters" % (len(ids), chars))

nats = 0.0
n = len(ids) - W
B = 512
for s in range(0, n, B):
    e = min(s + B, n)
    idx = np.arange(s, e)
    win = np.stack([ids[i:i + W] for i in idx])                  # (b, W)
    x = emb[win].reshape(len(idx), W * Dm)                        # (b, W*D)
    h = 1.0 / (1.0 + np.exp(-(x @ cW + cb)))                      # sigmoid concepts
    logits = h @ aW + ab                                          # (b, V)
    logits -= logits.max(axis=1, keepdims=True)
    lse = np.log(np.exp(logits).sum(axis=1))
    tgt = ids[idx + W]
    nats += float((lse - logits[np.arange(len(idx)), tgt]).sum())

bits = nats / np.log(2.0)
print("RESULT  tokens scored: %d" % n)
print("RESULT  bits per word-token: %.4f" % (bits / n))
print("RESULT  chars per word-token: %.4f" % (chars / len(ids)))
print("RESULT  bits per character: %.6f" % (bits / chars))
print("RESULT  word-level perplexity: %.4f" % float(np.exp(nats / n)))
