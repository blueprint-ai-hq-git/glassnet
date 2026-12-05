ROOT = os.path.dirname(os.path.abspath(__file__))  # resolved from this file; no machine path
"""Gated logit adjustment with the replication rule enforced in code.

Global logit adjustment did not replicate: win6koff +0.84, win6kon +0.49, scan12 +0.00 overall. The mid band moved on every checkpoint (+1.54 / +1.67 on
r21-500) but the top-20 band paid for it. So gate the correction on the model's OWN uncertainty - apply it only when the top1-top2 margin is below a
threshold - and protect confident answers. Decidable at inference; no target information is used.

REPLICATION IS THE BAR: a setting counts only if it clears +0.5 points OVERALL on ALL THREE checkpoints.

PREDICTIONS, WRITTEN BEFORE RUNNING:
  P1 gating beats the ungated correction on >= 2 of 3 checkpoints
  P2 at least one gated setting clears +0.5 on ALL THREE
  P3 within a fixed margin threshold the gain is monotone in tau
FALSIFIER: no setting clears +0.5 on all three -> calibration in any tested form is not the lever, the mid band needs a different explanation, and this
  line closes rather than being refined a third time.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, ROOT)
P = ROOT
W = P + "/data/chat/prepared_mix_ctrl_honest"
CHUNK, SCORE = 128, 64
NWIN = int(os.environ.get("NWIN", "104"))
TAUS = [0.2, 0.35, 0.5]
MARGINS = [0.5, 1.0, 2.0, 4.0, 1e9]                 # 1e9 = ungated
CKS = ["win6koff_K0_ep6000.npz", "win6kon_K8_ep6000.npz", "scan12_r090_6k_ep6000.npz"]


def one(ck, V, UNK, rank_of, prior, ids, N, hi):
    z = np.load(ck, allow_pickle=False)
    p = {k: z[k].astype(np.float64) for k in z.files if not k.startswith("bank_") and k != "__meta__"}
    H = p["Wh"].shape[0] if "Wh" in p else p["Wh1"].shape[0]
    emb = p["emb"]
    tie = "Wa" not in p
    keys = [(m, t) for m in MARGINS for t in TAUS] + [(1e9, 0.0)]
    ok = {k: 0 for k in keys}
    tot = {k: 0 for k in keys}
    mid_ok = {k: 0 for k in keys}
    mid_tot = {k: 0 for k in keys}
    rr = np.random.default_rng(4242)
    for _ in range(NWIN):
        i = int(rr.integers(hi, N - CHUNK - 2))
        tok = np.asarray(ids[i:i + CHUNK], dtype=np.int64)
        h = np.zeros(H)
        for t in range(CHUNK - 1):
            h = np.tanh(emb[tok[t]] @ p["Wx"] + h @ p["Wh"] + p["b"])
            if t < CHUNK - SCORE:
                continue
            s2 = np.sqrt(np.mean(h ** 2) + 1e-8)
            u = h / s2 * p["gain_ro"]
            lg = (u @ p["Wp"]) @ emb.T if tie else u @ p["Wa"] + p["ba"]
            if "Wd" in p:
                lg = lg + np.maximum(emb[tok[t]] @ p["Wd"], 0.0) @ emb.T
            lg = np.asarray(lg).copy()
            lg[UNK] = -1e9
            tgt = int(tok[t + 1])
            if tgt == UNK:
                continue
            o = np.argsort(-lg)
            margin = float(lg[o[0]] - lg[o[1]])
            is_mid = 20 <= rank_of[tgt] < 500
            for k in keys:
                m, tau = k
                pred = int(np.argmax(lg - tau * prior)) if (tau and margin < m) else int(o[0])
                hit = int(pred == tgt)
                ok[k] += hit; tot[k] += 1
                if is_mid:
                    mid_ok[k] += hit; mid_tot[k] += 1
    out = {}
    for k in keys:
        out[k] = (100.0 * ok[k] / max(tot[k], 1), 100.0 * mid_ok[k] / max(mid_tot[k], 1))
    return out


def main():
    words = json.load(open(W + "/vocab_v12000.json"))
    UNK = words.index("<unk>") if "<unk>" in words else 0
    V = len(words)
    cnt = np.load(P + "/lens/runs/token_counts_v12000.npy").astype(np.float64)
    order = np.argsort(-cnt)
    rank_of = np.empty(V, dtype=np.int64)
    rank_of[order] = np.arange(V)
    prior = np.log(np.maximum(cnt, 1.0) / cnt.sum())
    ids = np.load(W + "/ids_v12000.npy", mmap_mode="r")
    N = len(ids)
    hi = N - 500_000

    res = {}
    for c in CKS:
        res[c] = one(P + "/lens/runs/chat/" + c, V, UNK, rank_of, prior, ids, N, hi)
        b = res[c][(1e9, 0.0)]
        print("%-28s tau=0: overall %.2f%%  r21-500 %.2f%%" % (c, b[0], b[1]))
    print()
    print("%-9s %-5s | %s" % ("margin", "tau", "  ".join("%-18s" % c[:16] for c in CKS)))
    winners = []
    for m in MARGINS:
        for tau in TAUS:
            cells, gains = [], []
            for c in CKS:
                o, mid = res[c][(m, tau)]
                g = o - res[c][(1e9, 0.0)][0]
                gm = mid - res[c][(1e9, 0.0)][1]
                gains.append(g)
                cells.append("ov %+5.2f mid %+5.2f" % (g, gm))
            tag = "ungated" if m > 1e8 else "%.1f" % m
            mark = "  <== replicates" if min(gains) >= 0.5 else ""
            print("%-9s %-5.2f | %s%s" % (tag, tau, "  ".join(cells), mark))
            if min(gains) >= 0.5:
                winners.append((m, tau, gains))
    print()
    print("P2 settings clearing +0.5 on ALL THREE: %d" % len(winners))
    for m, tau, g in winners:
        print("   margin %s tau %.2f -> %s" % ("ungated" if m > 1e8 else "%.1f" % m, tau, " ".join("%+.2f" % x for x in g)))
    print("FALSIFIER: %s" % ("FIRED - no gated setting replicates; calibration is not the lever and this line closes"
                             if not winners else "did not fire"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
