ROOT = os.path.dirname(os.path.abspath(__file__))  # resolved from this file; no machine path
import os
"""Can 0.0046 nats be resolved at all? Measure the evaluation's own noise, paired by window.

The epoch-mode arm moved held-out loss by -0.0046 nats. That number is meaningless until we know the resolution of the scale it was read on. This script scores three
models on the SAME held-out windows - the shipped model with the block bypassed, and the two trained pass checkpoints - and works on PAIRED per-window differences,
which is the correct statistic because window difficulty dominates the variance.

It reports:
  - the per-window spread and the standard error of the mean at 40 and 200 windows
  - the paired mean difference and a bootstrap 95% interval for each checkpoint
  - whether the measured change is outside the interval, i.e. resolvable

No claim about depth is made from this. It only says what the instrument can see.
"""
import sys, json, numpy as np
sys.path.insert(0, ROOT)
from lens import block as B
P = ROOT
D = P + "/data/chat/prepared_mix_ctrl_honest"
SRC = P + "/lens/runs/chat/nodirect1024_wide60_lam1.0_data4m_e12_s0_best.npz"

ship = np.load(SRC, allow_pickle=True)
emb0, cW0, cb0, aW0, ab0 = ship["emb"], ship["concept.W"], ship["concept.b"], ship["answer.W"], ship["answer.b"]
V, Dm = emb0.shape
W = cW0.shape[0] // Dm

def load_arm(path):
    z = np.load(path, allow_pickle=True)
    Pz = {k: z[k].astype(np.float32) for k in z.files}
    blk = {k.replace("block.", ""): Pz[k] for k in Pz if k.startswith("block.")}
    blk["_d"], blk["_h"], blk["_g"] = Dm, 16, 4
    blk["_dh"], blk["_ff"] = Dm // 16, 4 * Dm
    blk["alpha"] = np.float32(1.0)
    return Pz, blk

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
starts = np.array(starts[:200])
print("held-out windows available and used: %d" % len(starts))

def loss_ship(start):
    win = np.asarray(ids[start:start+W], dtype=np.int64); tgt = int(ids[start+W])
    h = 1.0/(1.0+np.exp(-((emb0[win].reshape(1, W*Dm)) @ cW0 + cb0)))
    lg = (h @ aW0 + ab0)[0]
    m = lg.max(); return (m + np.log(np.exp(lg-m).sum())) - lg[tgt]

def loss_arm(Pz, blk, start):
    win = np.asarray(ids[start:start+W], dtype=np.int64); tgt = int(ids[start+W])
    y, _ = B.forward(blk, Pz["emb"][win], np.arange(W, dtype=np.float32))
    h = 1.0/(1.0+np.exp(-((y.reshape(1, W*Dm)) @ Pz["concept.W"] + Pz["concept.b"])))
    lg = (h @ Pz["answer.W"] + Pz["answer.b"])[0]
    m = lg.max(); return (m + np.log(np.exp(lg-m).sum())) - lg[tgt]

base = np.array([loss_ship(s) for s in starts])
print("shipped baseline over %d windows: mean %.4f  sd %.4f  SE(40) %.5f  SE(200) %.5f" % (
    len(base), base.mean(), base.std(ddof=1), base.std(ddof=1)/np.sqrt(40), base.std(ddof=1)/np.sqrt(len(base))))

rng = np.random.default_rng(0)
for name, path in (("pass1", P + "/lens/runs/chat/warmstart_pass1.npz"), ("pass2", P + "/lens/runs/chat/warmstart_pass2.npz")):
    Pz, blk = load_arm(path)
    arm = np.array([loss_arm(Pz, blk, s) for s in starts])
    d = arm - base                      # PAIRED per window: same window, same position
    bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    se40 = d[:40].std(ddof=1)/np.sqrt(40)
    print()
    print("%s: mean loss %.4f" % (name, arm.mean()))
    print("  paired diff %+.5f nats | sd of per-window diff %.5f | SE at 40 windows %.5f | SE at 200 windows %.5f" % (
        d.mean(), d.std(ddof=1), se40, d.std(ddof=1)/np.sqrt(len(d))))
    print("  bootstrap 95%% interval on the paired mean: [%+.5f, %+.5f]  -> %s" % (
        lo, hi, "RESOLVABLE (interval excludes 0)" if (lo > 0 or hi < 0) else "NOT RESOLVABLE (interval contains 0)"))
    print("  first-40-windows-only paired diff %+.5f (this is the number the arm reported)" % d[:40].mean())
