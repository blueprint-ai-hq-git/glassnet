import os
"""The definitive calibration numbers for scan9_ep1500, measured on the model's REAL forward path.

Every earlier attempt in this thread was wrong for a different reason: a broken entropy expression, a missing <unk> mask, a forward path without the direct Wd term, or a proxy metric.
This script fixes all four in one place and prints the guards that would have caught each:
  - sum(probs) beside every entropy figure                     (catches broken normalisation)
  - the forward path is named and includes the direct term     (catches measuring a different model)
  - <unk> is masked exactly as the sampler masks it            (catches the probe artefact)
  - accuracy AND entropy AND top-1 confidence together         (catches a proxy standing in for the real thing)

Held-out = the last 3% of the corpus, never trained on. Path used: readout(state) @ Wa + ba + relu(emb[last_input] @ Wd) @ emb.T.
"""
import importlib.util, numpy as np
P = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
spec = importlib.util.spec_from_file_location("ev9", P + "/tools/ev9_tmp.py") if False else None
W = P + "/data/chat/prepared_mix_ctrl_honest"
z = np.load(P + "/lens/runs/chat/scan9_ep1500.npz", allow_pickle=False)
p = {k: z[k].astype(np.float64) for k in z.files if k != "__meta__"}
import json
words = json.load(open(W + "/vocab_v12000.json"))
UNK = words.index("<unk>")
ids = np.load(W + "/ids_v12000.npy", mmap_mode="r")
V = p["Wa"].shape[1]; H = p["Wh"].shape[0]; lnV = float(np.log(V))
CH, N = 128, 40
start = int(len(ids) * 0.97)
print("path: readout(state) @ Wa + ba + relu(emb[last] @ Wd) @ emb.T   |  UNK masked=%s  |  sum(probs) printed" % True)

def state_seq(seq):
    h = np.zeros(H); hs = []
    for i in seq:
        h = np.tanh(p["emb"][i] @ p["Wx"] + h @ p["Wh"] + p["b"]); hs.append(h.copy())
    return np.array(hs)

def full_logits(hs, last_ids, Wa=None, use_direct=True):
    s = np.sqrt(np.mean(hs ** 2, axis=-1, keepdims=True) + 1e-8)
    h = (hs / s) * p["gain_ro"]
    lg = h @ (p["Wa"] if Wa is None else Wa) + (p["ba"] if Wa is None else np.zeros_like(p["ba"]))
    if use_direct and "Wd" in p:
        lg = lg + np.maximum(p["emb"][last_ids] @ p["Wd"], 0.0) @ p["emb"].T
    return lg

def report(tag, lg, y):
    lg = lg.copy(); lg[:, UNK] = -1e9
    m = lg.max(axis=1, keepdims=True); e = np.exp(lg - m); pr = e / e.sum(axis=1, keepdims=True)
    ent = float(-(pr * np.log(pr + 1e-300)).sum(axis=1).mean())
    print("%-26s entropy %7.4f nats (%5.2f%% unif) | sum(pr) %.12f | top1 %.4f | acc %6.2f%%" % (
        tag, ent, 100 * ent / lnV, float(pr.sum(1).mean()), float(pr.max(1).mean()), 100 * float((pr.argmax(1) == y).mean())))

rng = np.random.default_rng(0)
Wa_noise = rng.normal(0.0, float(np.std(p["Wa"])), size=p["Wa"].shape)
acc = {"trained": 0, "noise": 0}
lg_all, y_all = [], []
for c in range(N):
    s = start + c * CH
    x = np.asarray(ids[s:s + CH], dtype=np.int64); y = np.asarray(ids[s + 1:s + CH + 1], dtype=np.int64)
    hs = state_seq(x)
    lg_all.append(full_logits(hs, x)); y_all.append(y)
LG = np.concatenate(lg_all); YY = np.concatenate(y_all)
report("TRAINED (full path)", LG, YY)
LGN = np.concatenate([full_logits(state_seq(np.asarray(ids[start + c*CH:start + c*CH + CH], dtype=np.int64)),
                                  np.asarray(ids[start + c*CH:start + c*CH + CH], dtype=np.int64), Wa=Wa_noise) for c in range(N)])
report("NOISE READOUT control", LGN, YY)
print()
print("tokens scored: %d | vocab %d | chance %.4f%%" % (len(YY), V, 100.0 / V))
