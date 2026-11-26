"""Score the OLD concept-layer ship myself, from its arrays, with no trainer in the way.

Architecture recovered from the file itself: emb (12000 x 128), concept.W (4096 x 41), concept.b (41), answer.W (41 x 12000),
answer.b (12000), window 32, attention false. The middle of the network is 41 NAMED concepts - that is the whole point of the
old design and why it costs only ~2.2M parameters.

This prints held-out next-token accuracy and top-1/top-5 so the shipped 24.58% claim is checked by me rather than quoted.
"""
import json
import numpy as np

P = "/run/media/yahya/HARD DISK 4/GlassNet"
SHIP = P + "/lens/runs/chat/sz_d128_24_ep24.npz"
IDS = P + "/data/chat/prepared_mix_ctrl_honest/ids_v12000.npy"

z = np.load(SHIP, allow_pickle=True)
meta = json.loads(str(z["__meta__"])) if z["__meta__"].shape == () else {}
V, D, W = int(meta.get("V", 12000)), int(meta.get("D", 128)), int(meta.get("W", 32))
emb, cW, cb = z["emb"].astype(np.float32), z["concept.W"].astype(np.float32), z["concept.b"].astype(np.float32)
aW, ab = z["answer.W"].astype(np.float32), z["answer.b"].astype(np.float32)
concepts = [c["name"] for c in meta.get("concepts", [])]
print("ship: V=%d D=%d window=%d attention=%s concepts=%d (concept activation: sigmoid)" % (V, D, W, meta.get("attention"), len(concepts)))
print("params: emb %s + concept %s + answer %s = %s"
      % (format(emb.size, ","), format(cW.size + cb.size, ","), format(aW.size + ab.size, ","),
         format(emb.size + cW.size + cb.size + aW.size + ab.size, ",")))
print("first 8 concept names: %s" % concepts[:8])

ids = np.asarray(np.load(IDS, mmap_mode="r")[:600000], dtype=np.int64)
ids = np.where(ids < V, ids, 1)
cut = int(len(ids) * 0.9)
he = ids[cut:]
rng = np.random.default_rng(5)
starts = rng.integers(0, len(he) - W - 1, size=4000)

top1 = top5 = 0
nats = 0.0
for i in range(0, len(starts), 200):
    s = starts[i:i + 200]
    x = np.stack([he[j:j + W] for j in s])
    y = np.array([he[j + W] for j in s])
    flat = emb[x].reshape(len(s), W * D)
    c = 1.0 / (1.0 + np.exp(-(flat @ cW + cb)))      # SIGMOID: lens/model.py line 448, not ReLU
    logits = c @ aW + ab
    logits -= logits.max(axis=1, keepdims=True)
    p = np.exp(logits)
    p /= p.sum(axis=1, keepdims=True)
    nats += float(-np.log(p[np.arange(len(s)), y] + 1e-12).mean()) * len(s)
    top1 += int((logits.argmax(axis=1) == y).sum())
    top5 += int((np.argsort(-logits, axis=1)[:, :5] == y[:, None]).any(axis=1).sum())
n = len(starts)
print()
print("held-out next-token accuracy : %.2f%%   (shipped claim: 24.58%%)" % (100.0 * top1 / n))
print("held-out top-5 accuracy      : %.2f%%" % (100.0 * top5 / n))
print("held-out loss                : %.4f nats/token   (random guess %.4f)" % (nats / n, float(np.log(V))))
print("examples scored              : %s windows from tokens the model never trained on" % format(n, ","))
