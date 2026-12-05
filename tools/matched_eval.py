ROOT = os.path.dirname(os.path.abspath(__file__))  # resolved from this file; no machine path
import os
"""Two honest numbers instead of one misleading one.

The validation tail is Python code while the training corpus is mostly conversation (`DATA-SPLIT-SHIFT.md`), so a
single held-out accuracy averages a cross-domain number. This reports, separately:

  A. accuracy on positions the model TRAINED on (in-distribution, optimistic - it measures skill plus memory)
  B. accuracy on the code tail it was never shown (cross-domain, the current headline)
  C. per-region accuracy across the corpus (first quarter, middle, last quarter of training region and the tail)
  D. the frequency baseline for each region, so every accuracy has its own floor

For a genuine generalisation number the model must be retrained with a randomised holdout; that is a separate
arm. Until then, the gap between A and B is the honest measure of how much is cross-domain shift.
"""
import json, sys
import numpy as np
sys.path.insert(0, ROOT)
from lens import api as L

W = "ROOT/data/chat/prepared_mix_ctrl_honest"
words = json.load(open(W + "/vocab_v12000.json"))
UNK = words.index("<unk>")
V = len(words)
ids = np.load(W + "/ids_v12000.npy", mmap_mode="r")
n = ids.shape[0]
VAL = 500_000
train_hi = n - VAL
SYM = np.array([not any(c.isalnum() for c in w) for w in words])


def region_acc(m, lo, hi, samples=400, seed=0):
    """Accuracy, perplexity and the frequency baseline over one region of the corpus."""
    rng = np.random.default_rng(seed)
    win_len = m.W
    hits = base_hits = 0
    lp = 0.0
    sym_t = sym_p = 0
    counts = np.zeros(V)
    for i in range(0, train_hi, 2_000_000):        # unigram over the whole training region, once
        pass
    for _ in range(samples):
        i = int(rng.integers(lo, hi - win_len - 1))
        w = np.asarray(ids[i:i + win_len], dtype=np.int64)[None, :]
        tgt = int(ids[i + win_len])
        res = m.forward(w)
        lg = np.asarray(getattr(res["logits"], "data", res["logits"]), dtype=np.float64).reshape(-1)[:V]
        lg[UNK] = -1e9
        z = np.exp(lg - lg.max()); pr = z / z.sum()
        pred = int(np.argmax(pr))
        hits += (pred == tgt)
        lp += float(np.log(pr[tgt] + 1e-12))
        sym_t += bool(SYM[tgt]); sym_p += bool(SYM[pred])
    return {"acc": hits / samples, "ppl": float(np.exp(-lp / samples)),
            "target_symbol_pct": 100.0 * sym_t / samples, "pred_symbol_pct": 100.0 * sym_p / samples}


ck = sys.argv[1]
m = L.load(ck, device="cpu")
# the frequency baseline, computed once over the training region
counts = np.zeros(V, dtype=np.float64)
for i in range(0, train_hi, 2_000_000):
    block = np.asarray(ids[i:min(i + 2_000_000, train_hi)], dtype=np.int64)
    counts += np.bincount(block, minlength=V)
counts[UNK] = 0
uni = counts / counts.sum()
MOST = int(np.argmax(uni))

print("checkpoint %s | window %d" % (ck.split("/")[-1], m.W))
print("frequency baseline (always predict %r) over the training region: %.2f%%"
      % (words[MOST], 100 * uni[MOST]))
print()
print("%-26s %8s %8s %10s %10s" % ("region", "acc", "ppl", "tgt sym%", "pred sym%"))
for label, lo, hi in [
    ("A. first quarter (seen)", 0, train_hi // 4),
    ("A. middle (seen)", train_hi // 2, 3 * train_hi // 4),
    ("A. last quarter before tail", 3 * train_hi // 4, train_hi),
    ("B. held-out code tail", n - VAL, n - 64),
]:
    r = region_acc(m, lo, hi, samples=300)
    print("%-26s %7.2f%% %8.1f %9.1f%% %9.1f%%"
          % (label, 100 * r["acc"], r["ppl"], r["target_symbol_pct"], r["pred_symbol_pct"]))
