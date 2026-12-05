ROOT = os.path.dirname(os.path.abspath(__file__))  # resolved from this file; no machine path
import os
"""Did training destroy the state's memory, or did the initialisation never give it any?

The decay curve on scan9_ep1500 shows a token 16 steps back moving the state by 0.885%. Wh was initialised small, and a small Wh attenuates every step by construction, so the
decay may be built in before training starts.

Same measurement on the SAME corpus windows against:
  init    - lens.scan_direct.init(V, D, H, seed=0), the untouched initialisation
  trained - scan9_ep1500
plus the spectral picture of Wh in both (largest singular value: below 1 shrinks a perturbation every step).

This decides whether the fix is an initialisation change or a training change, which are different jobs.
"""
import sys, numpy as np
sys.path.insert(0, ROOT)
from lens import scan_direct as SD
P = ROOT
W = P + "/data/chat/prepared_mix_ctrl_honest"
ids = np.load(W + "/ids_v12000.npy", mmap_mode="r")
CH = 128; N = 12; start = int(len(ids) * 0.97)
rng = np.random.default_rng(0)
V, D, H = 12002, 128, 256

trained = {k: v.astype(np.float64) for k, v in np.load(P + "/lens/runs/chat/scan9_ep1500.npz", allow_pickle=False).items() if k != "__meta__"}
init = {k: np.asarray(v, dtype=np.float64) for k, v in SD.init(V, D, H, seed=0).items()}

def decay(p, ks):
    out = {k: [] for k in ks}
    for c in range(N):
        s0 = start + c * CH
        base = np.asarray(ids[s0:s0 + CH], dtype=np.int64).copy()
        h0 = np.zeros(H); h0s = []
        for i in base:
            h0 = np.tanh(p["emb"][i] @ p["Wx"] + h0 @ p["Wh"] + p["b"]); h0s.append(h0.copy())
        for k in ks:
            t = CH - 1
            perm = base.copy()
            perm[t - k] = int(rng.integers(0, V))
            if perm[t - k] == base[t - k]: continue
            h1 = np.zeros(H)
            for i in perm:
                h1 = np.tanh(p["emb"][i] @ p["Wx"] + h1 @ p["Wh"] + p["b"])
            out[k].append(float(np.linalg.norm(h1 - h0s[t]) / (np.linalg.norm(h0s[t]) + 1e-12)))
    return {k: float(np.mean(v)) for k, v in out.items()}

KS = (1, 2, 4, 8, 16, 32)
di = decay(init, KS); dt = decay(trained, KS)
print("%4s %12s %12s" % ("k", "init", "trained"))
for k in KS:
    print("%4d %11.3f%% %11.3f%%" % (k, 100 * di[k], 100 * dt[k]))
print()
si = float(np.linalg.svd(init["Wh"], compute_uv=False)[0]); st = float(np.linalg.svd(trained["Wh"], compute_uv=False)[0])
ni = float(np.linalg.norm(init["Wh"])); nt = float(np.linalg.norm(trained["Wh"]))
print("Wh largest singular value: init %.4f -> trained %.4f" % (si, st))
print("Wh Frobenius norm        : init %.3f -> trained %.3f" % (ni, nt))
print("|Wx| init %.3f trained %.3f | mean |emb| init %.4f trained %.4f" % (
    np.linalg.norm(init["Wx"]), np.linalg.norm(trained["Wx"]), np.abs(init["emb"]).mean(), np.abs(trained["emb"]).mean()))
print()
print("VERDICT: %s" % ("the decay is IMPOSED BY INITIALISATION - training did not create it" if di[16] < 2 * dt[16] or di[16] < 0.05 else
                       "training AMPLIFIED the decay relative to init"))
