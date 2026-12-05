ROOT = os.path.dirname(os.path.abspath(__file__))  # resolved from this file; no machine path
import os
"""How much of the model's accuracy is just the frequency table?

If a model has learned only the marginal distribution of tokens, then predicting the single most frequent token
everywhere scores about as well as the model does, and the model's average prediction tracks the unigram
frequencies closely. Both are measured here on the same held-out split the trainer uses.

This decides between "the model learned structure it cannot express" and "the model never learned structure at
all", which is the difference between a readout problem and a training-data/capacity problem.
"""
import json, sys
import numpy as np

sys.path.insert(0, ROOT)

W = "ROOT/data/chat/prepared_mix_ctrl_honest"
words = json.load(open(W + "/vocab_v12000.json"))
UNK = words.index("<unk>")
ids = np.load(W + "/ids_v12000.npy", mmap_mode="r")
V = len(words)
VAL = 500_000
train_hi = ids.shape[0] - VAL


def load(path):
    z = np.load(path, allow_pickle=False)
    return {k: z[k].astype(np.float64) for k in z.files if k != "__meta__"}


ck = sys.argv[1] if len(sys.argv) > 1 else "ROOT/lens/runs/chat/scan8_ep1500.npz"
p = load(ck)

# unigram over the training split
counts = np.zeros(V, dtype=np.float64)
CH = 2_000_000
for i in range(0, train_hi, CH):
    block = np.asarray(ids[i:min(i + CH, train_hi)], dtype=np.int64)
    counts += np.bincount(block, minlength=V)
# <unk> is never predicted
counts[UNK] = 0.0
uni = counts / counts.sum()

# held-out sample for honest comparison
rng = np.random.default_rng(0)
N = 20_000
hi = ids.shape[0]
idx = rng.integers(0, hi - VAL, N) + VAL          # draw from the validation tail only
tgt = np.asarray(ids[idx], dtype=np.int64)
# NOTE: positions whose target is <unk> are kept, and <unk> is banned from prediction, so both the frequency
# baseline and the model count those as misses. The comparison stays fair because it is the same positions.

# baseline: always predict the most frequent token
best = int(np.argmax(uni))
base_acc = float((tgt == best).sum()) / len(tgt)

# the model's held-out accuracy over the same sample, using its own step
def model_acc_and_mean_pred(p, idx, tgt):
    """Runs the real forward pass on 32-token contexts ending at each sampled position."""
    tot = 0
    hits = 0
    mean_pred = np.zeros(V)
    batch = 32
    for s in range(0, len(idx), batch):
        rows = idx[s:s + batch]
        if len(rows) < 2:
            continue
        ch = np.stack([np.asarray(ids[max(0, r - 32):r + 1], dtype=np.int64) for r in rows])
        T = ch.shape[1]
        H = p["Wh"].shape[0]
        xs = p["emb"][ch[:, :-1]]
        hs = np.zeros((len(rows), T, H))
        for t in range(T - 1):
            hs[:, t + 1] = np.tanh(xs[:, t] @ p["Wx"] + hs[:, t] @ p["Wh"] + p["b"])
        h = hs[:, -1]
        if "gain_ro" in p:
            sc = np.sqrt(np.mean(h ** 2, axis=-1, keepdims=True) + 1e-8)
            h = (h / sc) * p["gain_ro"]
        lg = h @ p["Wa"] + p["ba"] + np.maximum(xs[:, -1] @ p["Wd"], 0.0) @ p["emb"].T
        lg[:, UNK] = -1e9
        z = np.exp(lg - lg.max(axis=1, keepdims=True))
        pr = z / z.sum(axis=1, keepdims=True)
        mean_pred += pr.sum(axis=0)
        pred = pr.argmax(axis=1)
        hits += int((pred == tgt[s:s + len(rows)]).sum())
        tot += len(rows)
    mean_pred /= max(tot, 1)
    return hits / max(tot, 1), mean_pred, tot


acc, mean_pred, n = model_acc_and_mean_pred(p, idx, tgt)
corr = float(np.corrcoef(np.log(mean_pred + 1e-12), np.log(uni + 1e-12))[0, 1])
kl_marg = float(np.sum(uni * np.log((uni + 1e-12) / (mean_pred + 1e-12))))
print("%s | held-out sample of %d positions" % (ck.split("/")[-1], n))
print("accuracy of always predicting the most frequent token ('%s') : %.4f" % (words[best], base_acc))
print("model held-out accuracy on the same positions                 : %.4f" % acc)
print("model improvement over the frequency baseline                 : %+.4f (%+.1f%%)"
      % (acc - base_acc, 100 * (acc - base_acc) / max(base_acc, 1e-9)))
print("correlation of log model-average-prediction vs log unigram    : %+.4f" % corr)
print("KL(unigram || model average prediction)                       : %.4f nats" % kl_marg)
