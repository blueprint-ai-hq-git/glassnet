ROOT = os.path.dirname(os.path.abspath(__file__))  # resolved from this file; no machine path
import os
"""Is the symbol attractor a data fact or a model bias?

Both architectures loop on tokens like '*', '#' and '`'. Two possible causes with different fixes:
  (a) those tokens really are that frequent in the corpus, so the model is being faithful - the fix is data or
      decoding, not training;
  (b) the model over-predicts them relative to their true share, which is a bias worth fixing in training.

This measures the share of symbol tokens in the training corpus, the share of them in the held-out targets, the
share the model predicts, and the share of top-1 predictions that are symbols.
"""
import json, sys
import numpy as np

W = "ROOT/data/chat/prepared_mix_ctrl_honest"
words = json.load(open(W + "/vocab_v12000.json"))
UNK = words.index("<unk>")
ids = np.load(W + "/ids_v12000.npy", mmap_mode="r")
V = len(words)
VAL = 500_000
train_hi = ids.shape[0] - VAL

SYMBOLS = {i for i, w in enumerate(words) if w and not any(c.isalnum() for c in w)}
print("vocabulary entries that are pure symbols: %d of %d" % (len(SYMBOLS), V))
print("examples:", " ".join(sorted(words[i] for i in sorted(SYMBOLS))[:24]))

counts = np.zeros(V, dtype=np.float64)
for i in range(0, train_hi, 2_000_000):
    block = np.asarray(ids[i:min(i + 2_000_000, train_hi)], dtype=np.int64)
    counts += np.bincount(block, minlength=V)
total = counts.sum()
sym_share = counts[sorted(SYMBOLS)].sum() / total
print("\ntraining corpus: symbol tokens are %.2f%% of all tokens" % (100 * sym_share))
top = np.argsort(-counts)[:12]
print("top-12 tokens by frequency: " + ", ".join("%r %.2f%%" % (words[i], 100 * counts[i] / total) for i in top))

# held-out targets vs model predictions
sys.path.insert(0, ROOT)
from lens import api as L
ck = sys.argv[1] if len(sys.argv) > 1 else "ROOT/lens/runs/chat/gpu_d512_s0_best.npz"
m = L.load(ck, device="cpu")
Wd = m.W
rng = np.random.default_rng(3)
N = 2000
LO, HI = ids.shape[0] - VAL, ids.shape[0] - 64
tgt_sym = pred_sym = 0
pred_counts = np.zeros(V, dtype=np.float64)
for _ in range(N):
    i = int(rng.integers(LO, HI))
    win = np.asarray(ids[i:i + Wd], dtype=np.int64)[None, :]
    tgt = int(ids[i + Wd])
    res = m.forward(win)
    lg = np.asarray(getattr(res["logits"], "data", res["logits"]), dtype=np.float64).reshape(-1)[:V]
    lg[UNK] = -1e9
    lgw = np.where(lg > -1e8, lg, -np.inf)
    z = np.exp(lgw - lgw.max()); pr = z / z.sum()
    pred_counts += pr
    tgt_sym += tgt in SYMBOLS
    pred_sym += int(np.argmax(pr)) in SYMBOLS
pred_counts /= N
print("\nheld-out sample of %d positions:" % N)
print("targets that are symbols            : %.2f%%" % (100 * tgt_sym / N))
print("model top-1 predictions that are symbols: %.2f%%" % (100 * pred_sym / N))
print("model's mean probability mass on symbols: %.2f%%  (true share in corpus %.2f%%)"
      % (100 * pred_counts[sorted(SYMBOLS)].sum(), 100 * sym_share))
ratio = (pred_counts[sorted(SYMBOLS)].sum() / sym_share) if sym_share > 0 else float("nan")
print("over-prediction ratio (predicted symbol mass / true symbol share): %.2fx" % ratio)
print()
print("READ: ratio near 1.0 means the attractor is faithful to the data (fix data or decoding);")
print("      ratio well above 1.0 means the model itself exaggerates symbols (fix training).")
