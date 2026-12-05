"""Does our model actually USE word order? A direct test of the missing positional encoding.

Rationale from the comparison: the shipped checkpoint has no positional encoding. Its window is flattened into concept.W, so position can only matter through
which columns each token lands in. If order barely matters to the loss, the model is a bag-of-words with a concept bottleneck, and every future architecture
decision follows from knowing that for certain rather than inferring it.

Three conditions on identical windows and identical targets:
  true      - the real 32-token window
  shuffled  - the same 32 tokens in random order (same multiset, order destroyed)
  reversed  - the same window mirrored
If bits-per-token barely moves between them, order carries almost no information for this model.
"""
import json, numpy as np

P = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
D = P + "/data/chat/prepared_mix_ctrl_honest"
CK = P + "/lens/runs/chat/nodirect1024_wide60_lam1.0_data4m_e12_s0_best.npz"
N_WIN = 3000
rng = np.random.default_rng(0)

vocab = json.load(open(D + "/vocab_v12000.json"))
w2i = {}
for i, w in enumerate(vocab):
    w2i.setdefault(w, i)
unk = w2i.get("<unk>", 0)
toks = open(P + "/data/models/val_text.txt").read().split()
ids = np.array([w2i.get(t, unk) for t in toks], dtype=np.int64)

d = np.load(CK, allow_pickle=True)
emb, cW, cb, aW, ab = d["emb"], d["concept.W"], d["concept.b"], d["answer.W"], d["answer.b"]
Dm, V = emb.shape[1], emb.shape[0]
W = cW.shape[0] // Dm

starts = rng.integers(0, len(ids) - W - 1, size=N_WIN)
true_win = np.stack([ids[s:s + W] for s in starts])
tgt = ids[starts + W]

def score(windows):
    x = emb[windows].reshape(len(windows), W * Dm)
    h = 1.0 / (1.0 + np.exp(-(x @ cW + cb)))
    logits = h @ aW + ab
    logits -= logits.max(axis=1, keepdims=True)
    lse = np.log(np.exp(logits).sum(axis=1))
    nats = lse - logits[np.arange(len(windows)), tgt]
    return nats / np.log(2.0)          # bits per token

shuf = np.stack([rng.permutation(w) for w in true_win])
rev = true_win[:, ::-1].copy()

b_true, b_shuf, b_rev = score(true_win), score(shuf), score(rev)
print("windows: %d  (window=%d, vocab=%d)" % (N_WIN, W, V))
print("bits/token  true order     : %.4f" % b_true.mean())
print("bits/token  shuffled       : %.4f  (%+.4f vs true, %+.1f%%)" % (b_shuf.mean(), b_shuf.mean() - b_true.mean(), 100 * (b_shuf.mean() - b_true.mean()) / b_true.mean()))
print("bits/token  reversed       : %.4f  (%+.4f vs true, %+.1f%%)" % (b_rev.mean(), b_rev.mean() - b_true.mean(), 100 * (b_rev.mean() - b_true.mean()) / b_true.mean()))
_rel = 100 * (b_shuf.mean() - b_true.mean()) / b_true.mean()
# VERDICT IS COMPUTED FROM THE NUMBER, NOT ASSERTED FIRST. The first version of this file printed "effectively order-blind" next to a 32% effect, which is
# the verdict-check bug this project keeps catching: a correct number under a wrong conclusion. The threshold is stated here so the wording cannot drift.
if _rel < 5:
    print("VERDICT: destroying order costs only %.1f%% - the model is effectively order-blind" % _rel)
else:
    print("VERDICT: destroying order costs %.1f%% of the loss - the model DOES use order, and it gets that order" % _rel)
    print("         implicitly from which columns of concept.W each position writes to, not from any positional encoding.")
