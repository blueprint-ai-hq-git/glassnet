"""Does the model use the context it has? Accuracy and perplexity by available context length.

For each k in 1,2,4,8,16,24,32 the target token is predicted after exactly k real tokens, with the
remaining positions left-padded by id 0 - the trainer's own convention for short contexts. If accuracy
is flat in k, the window is decorative and a longer window would not help.

Prediction written before the run: accuracy rises with k, fastest between 1 and 8.
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from lens import api as L

IDS = "data/chat/prepared_mix_ctrl_honest/ids_v12000.npy"
VOCAB = "data/chat/prepared_mix_ctrl_honest/vocab_v12000.json"
words = json.load(open(VOCAB)); V = len(words)
UNK = words.index("<unk>") if "<unk>" in words else 0
ids = np.load(IDS, mmap_mode="r")
N = ids.shape[0]
LO, HI = N - 500_000, N - 64            # held-out tail, never trained on
ck = sys.argv[1]
m = L.load(ck, device="cpu")
W = m.W
rng = np.random.default_rng(7)
SAMP = 200
print(f"checkpoint {os.path.basename(ck)}: V={m.V} D={m.D} K={m.K} window={W}")
print(f"held-out range tokens {LO:,}..{HI:,} | {SAMP} samples per length\n")
print("  ctx   acc      ppl      vs random")
rows = []
for k in (1, 2, 4, 8, 16, 24, 32):
    hits, lp = 0, 0.0
    for _ in range(SAMP):
        i = int(rng.integers(LO, HI))
        ctx = np.asarray(ids[i:i + k], dtype=np.int64)
        tgt = int(ids[i + k])
        win = np.concatenate([np.zeros(W - k, dtype=np.int64), ctx])[-W:] if k < W else ctx[-W:]
        out = m.forward(np.asarray([win], dtype=np.int64))
        lg = np.asarray(getattr(out["logits"], "data", out["logits"]), dtype=np.float64).reshape(-1)[:m.V]
        lg[UNK] = -1e9
        z = np.exp(lg - lg.max()); pr = z / z.sum()
        hits += int(pr.argmax() == tgt)
        lp += -np.log(pr[tgt] + 1e-12)
    acc = hits / SAMP; ppl = float(np.exp(lp / SAMP))
    rows.append((k, acc, ppl))
    print(f"  {k:>3}   {acc*100:6.2f}%  {ppl:8.2f}   {acc/(1/V)*1:.1f}x".replace("x", "x chance"))
best = max(rows, key=lambda r: r[1]); worst = min(rows, key=lambda r: r[1])
print(f"\nbest context {best[0]} ({best[1]*100:.2f}%), worst {worst[0]} ({worst[1]*100:.2f}%)")
print("VERDICT:", "context is used (accuracy rises with length)" if best[0] > worst[0] + 1
      else "context is NOT used: accuracy is flat in length")
