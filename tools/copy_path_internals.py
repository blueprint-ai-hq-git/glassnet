"""Is the copy path even capable of responding to a penalty? Measured before trying a stronger lambda.

The copy-pressure penalty cut copying at epoch 1 (window mass 36.9% -> 29.7%) and the gain was gone by epoch 3
(30.8% -> 29.1%, accuracy +0.08 pp). Before turning the dial up - which is guessing - this looks at whether the
copy path has the machinery to change at all.

PREDICTION, recorded before measuring: most of the copy-path units will be DEAD (relu output 0), so the effective
capacity of the echo is a small number of units, and a mass penalty has little leverage. If instead the units are
alive and spread evenly, the penalty is fighting the cross-entropy objective rather than a capacity limit, and the
lever is the objective, not the size of lambda.
"""
import json, sys
import numpy as np
sys.path.insert(0, "/run/media/yahya/HARD DISK 4/GlassNet")
sys.path.insert(0, "/run/media/yahya/HARD DISK 4/GlassNet/lens/scripts")
from lens import api as L
import chat_data
import os
os.environ["CHAT_DATA_DIR"] = "/run/media/yahya/HARD DISK 4/GlassNet/data/chat/prepared_mix_ctrl_honest"

W = "/run/media/yahya/HARD DISK 4/GlassNet/data/chat/prepared_mix_ctrl_honest"
ck = sys.argv[1]
m = L.load(ck, device="cpu")
d = chat_data.build()
split = np.load(W + "/split_matched_v1.npy")
assert np.asarray(split).shape[0] == len(d["bounds"]) - 1
Xv, Yv, _ = chat_data.make_windows(d["ids"], d["bounds"], split, m.W, which=1,
                                   return_index=True, max_windows=400, seed=11)
X = np.asarray(Xv, dtype=np.int64)
DM = np.asarray(m.dmix.data, dtype=np.float64)
E = np.asarray(m.emb.data, dtype=np.float64)

print("PREDICTION (before measuring): most copy units are dead, so the echo has little capacity to change.")
print("checkpoint %s | dmix %s" % (ck.split("/")[-1], DM.shape))
alive_fracs, contribs = [], []
for i in range(0, len(X), 100):
    xb = X[i:i + 100]
    out = m.forward(xb)
    xf = np.asarray(out["window_input"].data, dtype=np.float64).reshape(len(xb), -1)
    pre = xf @ DM                     # (N, D) copy-path units
    alive_fracs.append(float((pre > 0).mean()))
    act = np.maximum(pre, 0.0)
    # contribution of each unit to copy-path logit variance: (act^2) * ||E_col||^2
    en = (act ** 2).sum(0) * (E ** 2).sum(0)
    contribs.append(en / (en.sum() + 1e-12))
alive = float(np.mean(alive_fracs))
c = np.mean(np.asarray(contribs), axis=0)
order = np.argsort(-c)
top1, top5, top10 = c[order[0]], c[order[:5]].sum(), c[order[:10]].sum()
print()
print("copy-path units alive (relu > 0): %.1f%% of %d units" % (100 * alive, DM.shape[1]))
print("share of copy-path logit energy held by:")
print("  top 1 unit  : %.1f%%" % (100 * top1))
print("  top 5 units : %.1f%%" % (100 * top5))
print("  top 10 units: %.1f%%" % (100 * top10))
print("VERDICT:", "capacity-limited (few live units carry the echo)" if alive < 0.5 or top10 > 0.8
      else "units are alive and spread - the penalty is fighting the objective, not a capacity limit")
