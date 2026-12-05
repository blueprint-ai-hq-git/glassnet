"""Is the recurrence load-bearing at all?

Context length buys 0.00 points (15.62% flat from 16 to 128 tokens), which says the model is not using its context. The sharp test written before this ran:

  STATE ABLATION - carry h = 0 at every step, so each prediction sees only the current token.
  BAR, fixed in advance: if zeroing the state costs less than 1 point of accuracy, the recurrence is DECORATIVE.

Three arms, same 5,120 held-out tokens, same forward path, same UNK masking, sum(probs) printed:
  full      - the model as shipped
  zero      - h reset to 0 every step (no carried information at all)
  shuffled  - the window's tokens are permuted before the state pass, so the multiset of context is identical but the order is destroyed
"""
import json, numpy as np
P = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
W = P + "/data/chat/prepared_mix_ctrl_honest"
words = json.load(open(W + "/vocab_v12000.json")); UNK = words.index("<unk>")
z = np.load(P + "/lens/runs/chat/scan9_ep1500.npz", allow_pickle=False)
p = {k: z[k].astype(np.float64) for k in z.files if k != "__meta__"}
ids = np.load(W + "/ids_v12000.npy", mmap_mode="r")
H = p["Wh"].shape[0]; V = p["Wa"].shape[1]; lnV = float(np.log(V))
CH, N = 128, 40; start = int(len(ids) * 0.97)
rng = np.random.default_rng(0)

def run(seq, mode):
    h = np.zeros(H); hs = []; last = []
    if mode == "shuffled":
        seq_in = rng.permutation(np.asarray(seq))
    else:
        seq_in = np.asarray(seq)
    for i in seq_in:
        h = np.tanh(p["emb"][i] @ p["Wx"] + h @ p["Wh"] + p["b"])
        if mode == "zero":
            hs.append(np.zeros(H)); last.append(int(i))
        else:
            hs.append(h.copy()); last.append(int(i))
    return np.array(hs), np.array(last)

def logits(hs, last_ids):
    s = np.sqrt(np.mean(hs ** 2, axis=-1, keepdims=True) + 1e-8)
    lg = ((hs / s) * p["gain_ro"]) @ p["Wa"] + p["ba"]
    if "Wd" in p:
        lg = lg + np.maximum(p["emb"][last_ids] @ p["Wd"], 0.0) @ p["emb"].T
    lg = lg.copy(); lg[:, UNK] = -1e9
    return lg

print("%-9s %9s %11s %10s %10s" % ("arm", "acc%", "entropy", "sum(pr)", "top1"))
res = {}
for mode in ("full", "zero", "shuffled"):
    A = E = T = tot = 0; sp = 0.0; TP = 0.0
    for c in range(N):
        s0 = start + c * CH
        x = np.asarray(ids[s0:s0 + CH], dtype=np.int64); y = np.asarray(ids[s0 + 1:s0 + CH + 1], dtype=np.int64)
        hs, last = run(x, mode)
        lg = logits(hs, last)
        m = lg.max(axis=1, keepdims=True); e = np.exp(lg - m); pr = e / e.sum(axis=1, keepdims=True)
        A += int((pr.argmax(1) == y).sum()); tot += len(y)
        E += float(-(pr * np.log(pr + 1e-300)).sum(axis=1).mean()) * len(y)
        sp += float(pr.sum(axis=1).mean()) * len(y); T += len(y)
        TP += float(pr.max(axis=1).mean()) * len(y)   # accumulated over ALL chunks, not leaked from the last one
    res[mode] = (100 * A / tot, E / tot, sp / tot, TP / tot)
    print("%-9s %8.2f%% %11.4f %10.6f %10.4f" % (mode, res[mode][0], res[mode][1], res[mode][2], res[mode][3]))
print()
d = res["full"][0] - res["zero"][0]
ds = res["full"][0] - res["shuffled"][0]
print("cost of zeroing the state : %+.2f points" % -d)
print("cost of destroying the order: %+.2f points" % -ds)
print("VERDICT: %s" % ("THE RECURRENCE IS DECORATIVE - zeroing the state costs under 1 point" if abs(d) < 1.0
                       else "the recurrence carries measurable information (%.1f points)" % d))
