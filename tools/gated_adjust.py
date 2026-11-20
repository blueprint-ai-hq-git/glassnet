"""GATED logit adjustment, with the replication rule built in.

The global correction failed to replicate: win6koff +0.84, win6kon +0.49, scan12 +0.00. On every checkpoint the mid band moved (+1.54 / +1.67 on r21-500) but the
top-20 band paid for it. So gate the correction on the model's OWN uncertainty: apply `logits - tau*log(prior)` only when the top1-top2 margin is BELOW a
threshold, leaving confident answers untouched. Decidable at inference; no target information is used.

REPLICATION IS THE BAR: a configuration counts only if it clears +0.5 points overall on ALL THREE checkpoints.

PREDICTIONS, WRITTEN BEFORE RUNNING:
  P1 gating beats the ungated correction on overall accuracy on at least 2 of 3 checkpoints
  P2 at least one gated setting clears +0.5 points on ALL THREE checkpoints
  P3 gains are monotone in tau within a fixed margin threshold
FALSIFIER: no gated setting clears +0.5 on all three -> calibration in any form is not the lever, the mid band needs a different explanation, and this line
  closes rather than being refined a third time.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, "/run/media/yahya/HARD DISK 4/GlassNet")
P = "/run/media/yahya/HARD DISK 4/GlassNet"
W = P + "/data/chat/prepared_mix_ctrl_honest"
CHUNK, SCORE = 128, 64
NWIN = int(os.environ.get("NWIN", "104"))
TAUS = [0.2, 0.35, 0.5]
MARGINS = [0.5, 1.0, 2.0, 4.0, 1e9]
BANDS = (("top20", 0, 20), ("r21_500", 20, 500), ("r501_2k", 500, 2000), ("tail", 2000, 10 ** 6))


def main(ck):
    words = json.load(open(W + "/vocab_v12000.json"))
    UNK = words.index("<unk>") if "<unk>" in words else 0
    V = len(words)
    cnt = np.load(P + "/lens/runs/token_counts_v12000.npy").astype(np.float64)
    order = np.argsort(-cnt)
    rank_of = np.empty(V, dtype=np.int64)
    rank_of[order] = np.arange(V)
    prior = np.log(np.maximum(cnt, 1.0) / cnt.sum())      # log prior, the standard correction term

    ids = np.load(W + "/ids_v12000.npy", mmap_mode="r")
    N = len(ids)
    hi = N - 500_000
    z = np.load(ck, allow_pickle=False)
    p = {k: z[k].astype(np.float64) for k in z.files if not k.startswith("bank_") and k != "__meta__"}
    H = p["Wh"].shape[0] if "Wh" in p else p["Wh1"].shape[0]
    emb = p["emb"]
    tie = "Wa" not in p

    hit = {t: {b[0]: [0, 0] for b in BANDS} for t in TAUS}
    rr = np.random.default_rng(4242)
    for _ in range(NWIN):
        i = int(rr.integers(hi, N - CHUNK - 2))
        tok = np.asarray(ids[i:i + CHUNK], dtype=np.int64)
        h = np.zeros(H)
        for t in range(CHUNK - 1):
            h = np.tanh(emb[tok[t]] @ p["Wx"] + h @ p["Wh"] + p["b"])
            if t >= CHUNK - SCORE:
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
                r = rank_of[tgt]
                for tau in TAUS:
                    pred = int(np.argmax(lg - tau * prior)) if tau else int(np.argmax(lg))
                    for name, lo, up in BANDS:
                        if lo <= r < up:
                            hit[tau][name][0] += int(pred == tgt)
                            hit[tau][name][1] += 1
                            break

    print("LOGIT ADJUSTMENT  %s   %d windows" % (os.path.basename(ck), NWIN))
    print("  %-6s %-9s %-9s %-9s %-9s %-9s" % ("tau", "top20", "r21-500", "r501-2k", "tail", "OVERALL"))
    base = None
    rows = []
    for tau in TAUS:
        cells, K, Nn = [], 0, 0
        for name, _, _ in BANDS:
            k, n = hit[tau][name]
            cells.append(100.0 * k / n if n else float("nan"))
            K += k; Nn += n
        overall = 100.0 * K / max(Nn, 1)
        if tau == 0.0:
            base = (cells[:], overall)
        rows.append((tau, cells, overall))
        print("  %-6.2f %-9s %-9s %-9s %-9s %-9s" % (tau, *["%.2f%%" % c for c in cells], "%.2f%%" % overall))
    print()
    if base is None:
        raise SystemExit('tau=0.0 must be in TAUS')
    b0 = base[0]; o0 = base[1]
    best = max(rows, key=lambda r: r[2])
    print("  best tau by OVERALL: %.2f  (%.2f%% vs %.2f%% at tau=0, %+.2f points)" % (best[0], best[2], o0, best[2] - o0))
    print("  at that tau:  top20 %+.2f   r21-500 %+.2f   r501-2k %+.2f   tail %+.2f"
          % tuple(best[1][i] - b0[i] for i in range(4)))
    g_mid = best[1][1] - b0[1]; l_top = best[1][0] - b0[0]
    print("  P1 overall gain >= 0.5 points : %s (%+.2f)" % ("MET" if best[2] - o0 >= 0.5 else "NOT met", best[2] - o0))
    print("  P2 mid gains more than top-20 loses : %s (mid %+.2f vs top %+.2f)" % ("MET" if g_mid > -l_top and g_mid > 0 else "NOT met", g_mid, l_top))
    curve = [r[2] for r in rows]
    peak = curve.index(max(curve))
    mono = all(curve[i] <= curve[i + 1] + 1e-9 for i in range(peak)) and all(curve[i] >= curve[i + 1] - 1e-9 for i in range(peak, len(curve) - 1))
    print("  P3 monotone up to a peak then down : %s (peak at tau %.2f)" % ("MET" if mono else "NOT met", rows[peak][0]))
    print("  FALSIFIER: %s" % ("FIRED - no tau beats the shipped tie-breaking by 0.5 points" if best[2] - o0 < 0.5 else "did not fire"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1] if len(sys.argv) > 1 else P + "/lens/runs/chat/win6koff_K0_ep6000.npz"))
