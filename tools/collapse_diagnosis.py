ROOT = os.path.dirname(os.path.abspath(__file__))  # resolved from this file; no machine path
import os
"""Who decides the argmax: the state, or the last token alone?

Run 8 collapsed to the same generation for every prompt while its output distribution sat at 99.8% of uniform
entropy. Both facts are consistent with: the argmax is decided by the DIRECT term (a function of the last
token and the token embeddings) and the state contributes almost nothing to the ranking.

This samples real held-out contexts and asks, per context:
  - the full model's argmax
  - the argmax when the state term is zeroed (direct term decides alone)
  - the argmax when the direct term is zeroed (state term decides alone)
  - how often those agree, plus the top-1 probability and the top-1/top-2 gap

If full == direct-only almost always and full == state-only almost never, the answer is unambiguous and E4's
collapse is explained: the model is a bigram table with a very expensive recurrent decoration.
"""
import json, sys
import numpy as np
sys.path.insert(0, ROOT)

W = "ROOT/data/chat/prepared_mix_ctrl_honest"
words = json.load(open(W + "/vocab_v12000.json"))
UNK = words.index("<unk>")
ids = np.load(W + "/ids_v12000.npy", mmap_mode="r")


def load(path):
    z = np.load(path, allow_pickle=False)
    return {k: z[k].astype(np.float64) for k in z.files if k != "__meta__"}


def forward(p, chunk):
    """Return hs (T+1,H) and dd (T,D) for a single context."""
    H = p["Wh"].shape[0]
    xs = p["emb"][chunk[:-1]]
    hs = np.zeros((len(chunk), H))
    for t in range(len(chunk) - 1):
        hs[t + 1] = np.tanh(xs[t] @ p["Wx"] + hs[t] @ p["Wh"] + p["b"])
    dd = np.maximum(xs @ p["Wd"], 0.0)
    return hs, dd, xs


def masked_argmax(lg):
    lg = lg.copy(); lg[UNK] = -np.inf
    return int(np.argmax(lg))


ck = sys.argv[1] if len(sys.argv) > 1 else "ROOT/lens/runs/chat/scan8_ep1500.npz"
N = int(sys.argv[2]) if len(sys.argv) > 2 else 200
p = load(ck)
rng = np.random.default_rng(0)
same_direct = same_state = 0
top1_probs, gaps, ents, uniq_argmax = [], [], [], set()
for _ in range(N):
    i = int(rng.integers(0, ids.shape[0] - 40))
    chunk = np.asarray(ids[i:i + 33], dtype=np.int64)
    hs, dd, xs = forward(p, chunk)
    h = hs[-1]
    if "gain_ro" in p:
        s = np.sqrt(np.mean(h ** 2) + 1e-8)
        h = (h / s) * p["gain_ro"]
    st = h @ p["Wa"] + p["ba"]
    di = dd[-1] @ p["emb"].T
    full = st + di
    a_full = masked_argmax(full)
    if a_full == masked_argmax(di):
        same_direct += 1
    if a_full == masked_argmax(st):
        same_state += 1
    lg = full.copy(); lg[UNK] = -np.inf
    z = np.exp(lg - lg.max()); pr = z / z.sum()
    order = np.argsort(-pr)
    top1_probs.append(float(pr[order[0]]))
    gaps.append(float(pr[order[0]] - pr[order[1]]))
    ents.append(float(-(pr * np.log(pr + 1e-12)).sum()))
    uniq_argmax.add(a_full)

print("%s | %d held-out contexts" % (ck.split("/")[-1], N))
print("full argmax == direct-only argmax : %5.1f%%" % (100 * same_direct / N))
print("full argmax == state-only argmax  : %5.1f%%" % (100 * same_state / N))
print("distinct argmax tokens over %d contexts: %d" % (N, len(uniq_argmax)))
print("mean top-1 probability : %.6f  (uniform would be %.6f)" % (np.mean(top1_probs), 1.0 / len(words)))
print("mean top-1/top-2 gap   : %.3e" % np.mean(gaps))
print("mean entropy           : %.3f  (max %.3f)" % (np.mean(ents), np.log(len(words))))
