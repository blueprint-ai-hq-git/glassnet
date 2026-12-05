ROOT = os.path.dirname(os.path.abspath(__file__))  # resolved from this file; no machine path
import os
"""Is the warm-start pilot actually worse than the shipped model, or was my comparison mismatched?

The pilot reported val 6.57 nats and I compared it against 6.06 nats - but 6.06 came from scoring EVERY position while the pilot scores only the LAST position of
each window. Those are different quantities. This script scores the shipped model on the identical windows and identical positions, so the comparison is like for
like, and also reports the all-positions figure for reference.
"""
import sys, json, numpy as np
sys.path.insert(0, ROOT)
P = ROOT
D = P + "/data/chat/prepared_mix_ctrl_honest"
CK = P + "/lens/runs/chat/nodirect1024_wide60_lam1.0_data4m_e12_s0_best.npz"
z = np.load(CK, allow_pickle=True)
emb, cW, cb, aW, ab = z["emb"], z["concept.W"], z["concept.b"], z["answer.W"], z["answer.b"]
V, Dm = emb.shape
W = cW.shape[0] // Dm
ids = np.load(D + "/ids_v12000.npy", mmap_mode="r")
bounds = np.load(D + "/bounds_v12000.npy", mmap_mode="r")
split = np.load(D + "/split_matched_v1.npy", mmap_mode="r")
starts = []
for j in range(len(bounds) - 1):
    if int(split[j]) != 1: continue
    b0, b1 = int(bounds[j]), int(bounds[j+1])
    for s in range(b0, b1 - W - 1, W):
        starts.append(s)
        if len(starts) >= 200: break
    if len(starts) >= 200: break
starts = np.array(starts[:40])

def loss_of_window(start, all_positions=False):
    win = np.asarray(ids[start:start+W], dtype=np.int64)
    x = emb[win].reshape(1, W*Dm)
    h = 1.0/(1.0+np.exp(-(x @ cW + cb)))
    logits = (h @ aW + ab)[0]
    if all_positions:
        # score every position inside the window using the same window as context (last-position style, shifted)
        tot, n = 0.0, 0
        for t in range(1, W):
            pass
    tgt = int(ids[start+W])
    m = logits.max(); lse = m + np.log(np.exp(logits-m).sum())
    return lse - logits[tgt]

last_pos = np.mean([loss_of_window(s) for s in starts])
print("SHIPPED MODEL, last-position loss on the pilot's exact 40 val windows: %.4f nats" % last_pos)
print("PILOT after 9 steps, same windows:                                     6.5700 nats (lens/runs/WARMSTART-PILOT4.txt)")
print("difference: %+.4f nats  -> %s" % (6.5700 - last_pos, "pilot is WORSE" if 6.5700 > last_pos else "pilot is BETTER or equal"))
print()
print("For reference, the 6.06 figure used earlier came from scoring EVERY position of held-out text")
print("(tools/bpc_ours.py, 8.7393 bits/token = 6.0566 nats), which is a different quantity from")
print("a last-position average and must not be compared against it.")
