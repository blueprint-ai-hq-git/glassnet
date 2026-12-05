ROOT = os.path.dirname(os.path.abspath(__file__))  # resolved from this file; no machine path
import os
"""Where does the input actually reach the logits?

logits = h @ Wa + ba  +  relu(emb[last_token] @ Wd) @ emb.T

Two terms: a state term (the whole recurrent computation) and a direct term (the last token's own embedding,
shaped by Wd). If the direct term dominates the variance across the vocabulary, then the logits are almost
entirely a function of the last token, the state's contribution is swamped, and the near-zero KL across
prompts is a consequence of the architecture rather than of anything the state failed to learn.

Reports, per prompt: the size of each term, and the KL across the six prompts when each term is allowed to
vary alone (ablation by construction, not a retrained model).
"""
import json, re, sys
import numpy as np

W = "ROOT/data/chat/prepared_mix_ctrl_honest"
words = json.load(open(W + "/vocab_v12000.json"))
UNK = words.index("<unk>"); stoi = {w: i for i, w in enumerate(words)}
QS = ["hello", "quantum", "sad", "france", "computer", "sea"]


def load(path):
    z = np.load(path, allow_pickle=False)
    return {k: z[k].astype(np.float64) for k in z.files if k != "__meta__"}


def enc(t):
    return [stoi.get(x, UNK) for x in re.findall(r"[A-Za-z']+|[0-9]+|[^\sA-Za-z0-9]", t.lower())]


def state(p, q):
    h = np.zeros(p["Wh"].shape[0])
    for i in enc(q):
        h = np.tanh(p["emb"][i] @ p["Wx"] + h @ p["Wh"] + p["b"])
    return h


def terms(p, q):
    """Return (state logits, direct logits). The readout normalisation is applied to the state the same way
    the training step applies it, so the numbers match the model that is actually running."""
    h = state(p, q)
    if "gain_ro" in p:
        s = np.sqrt(np.mean(h ** 2) + 1e-8)
        h = (h / s) * p["gain_ro"]
    st = h @ p["Wa"] + p["ba"]
    if "Wd" in p:
        d = np.maximum(p["emb"][enc(q)[-1]] @ p["Wd"], 0.0)
        di = d @ p["emb"].T
    else:
        di = np.zeros_like(st)
    return st, di


def softmax(x):
    x = x.copy(); x[UNK] = -1e9
    z = np.exp(x - x.max()); return z / z.sum()


def kl_of(vecs):
    P = [softmax(v) for v in vecs]
    return max(abs(float(np.sum(P[a] * np.log((P[a] + 1e-12) / (P[b] + 1e-12)))))
               for a in range(len(P)) for b in range(a + 1, len(P)))


ck = sys.argv[1] if len(sys.argv) > 1 else "ROOT/lens/runs/chat/scan8_ep1000.npz"
p = load(ck)
print(ck.split("/")[-1], "| readout norm in checkpoint:", "gain_ro" in p)
rows = [(q,) + terms(p, q) for q in QS]
print("%-10s %10s %10s %8s" % ("prompt", "state sd", "direct sd", "ratio"))
for q, st, di in rows:
    print("%-10s %10.4f %10.4f %8.1f" % (q, np.std(st), np.std(di), np.std(di) / max(np.std(st), 1e-9)))
print()
print("KL across the six prompts, full logits          : %.4f" % kl_of([st + di for _, st, di in rows]))
print("KL when ONLY the state may vary (direct frozen) : %.4f" % kl_of([st + rows[0][2] for _, st, _ in rows]))
print("KL when ONLY the direct term may vary (state frozen): %.4f" % kl_of([rows[0][1] + di for _, _, di in rows]))
