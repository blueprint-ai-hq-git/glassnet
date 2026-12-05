ROOT = os.path.dirname(os.path.abspath(__file__))  # resolved from this file; no machine path
"""Which side of the instrument is wrong: the WINDOWS or the FORWARD PASS?

The trainer's own held-out line reads about 2 points higher than `tools/eval_any.py` on the SAME checkpoint at the same window count
(14.75 vs 12.97, 16.03 vs 13.88, 10.50 vs 9.95 at 3000 steps; and 22.82 vs 20.30 at 6000). The measured draw noise is only 0.41 points,
so this is a protocol difference, and it is now the largest unexplained number in the project - bigger than every effect measured today.

Two candidate causes, and they are separable:
  (A) the two tools draw DIFFERENT WINDOWS (the trainer uses rng(999), the evaluator rng(4242)), so the 2 points is window selection;
  (B) the two FORWARD PASSES differ (normalisation, the direct path, which state is read, chunk alignment).

This test removes (A) by construction: both arms score the SAME window indices. Whatever difference survives is the forward pass.

Arm T uses the trainer's own certified code path (`lens.train_tokmem.forward_backward(..., want_grads=False)`), the exact function that produces the
HELD-OUT line. Arm E reimplements the forward the way `tools/eval_any.py` does. Both are given the same checkpoint, the same tokens and the same
scored positions, so any disagreement is code, not sampling.

PREDICTIONS, WRITTEN BEFORE RUNNING:
  P1 on identical windows the two arms agree to within 0.5 points (then the 2-point gap is purely window selection)
  P2 if they disagree, the difference is systematic in one direction on every window (a forward-pass bug, not noise)
FALSIFIER: agreement within 0.5 points -> the evaluator is fine and the trainer's line is fine, and the discrepancy is which windows each draws,
  which means every single-instrument comparison in this project needs the same draw to be valid.
"""
import os
import sys

import numpy as np

sys.path.insert(0, ROOT)
from lens import train_tokmem as TT

P = ROOT
W = P + "/data/chat/prepared_mix_ctrl_honest"
CHUNK, SCORE = 128, 64
NWIN = int(os.environ.get("NWIN", "20"))


def main(ck):
    import json
    words = json.load(open(W + "/vocab_v12000.json"))
    UNK = words.index("<unk>") if "<unk>" in words else 0
    V = len(words)
    ids = np.load(W + "/ids_v12000.npy", mmap_mode="r")
    N = len(ids)
    train_hi = N - 500_000

    z = np.load(ck, allow_pickle=False)
    p = {k: z[k] for k in z.files if not k.startswith("bank_") and k != "__meta__"}
    bank = {k[5:]: z[k] for k in z.files if k.startswith("bank_")}
    K = bank["Wq"].shape[0] if "Wq" in bank else 0
    tie = "Wa" not in p
    H = p["Wh"].shape[0] if "Wh" in p else p["Wh1"].shape[0]
    emb = p["emb"].astype(np.float64)
    pos = np.arange(CHUNK - SCORE, CHUNK)

    rr = np.random.default_rng(2024)
    wins = [int(rr.integers(train_hi, N - CHUNK - 2)) for _ in range(NWIN)]

    def arm_T(i):
        """The trainer's own path. ch is CHUNK+1 tokens; it scores positions pos with targets ch[1:][pos]."""
        ch = np.asarray(ids[i:i + CHUNK + 1], dtype=np.int64)[None, :]
        b = {k: v.copy() for k, v in bank.items()}
        _, a, _, _, _ = TT.forward_backward(p, b, ch, pos, UNK, K, want_grads=False, tie=tie)
        return 100.0 * a

    def arm_E(i):
        """eval_any's reimplementation, same tokens, same scored positions, same state-to-logits path."""
        tok = np.asarray(ids[i:i + CHUNK], dtype=np.int64)
        h = np.zeros(H)
        C = np.zeros((max(K, 1), emb.shape[1]))
        Km = np.zeros((max(K, 1), H))
        filled = np.zeros(max(K, 1), dtype=bool)
        hit = tot = 0
        for t in range(CHUNK - 1):
            h = np.tanh(emb[tok[t]] @ p["Wx"] + h @ p["Wh"] + p["b"])
            hs = h
            if K:
                q = hs @ bank["Wq"].astype(np.float64)
                k = hs @ bank["Wk"].astype(np.float64)
                s = np.where(filled, (Km @ q) / np.sqrt(H), -1e9)
                a = np.exp(s - s.max())
                a = a / a.sum() if filled.any() else np.zeros_like(a)
                hs = hs + np.tanh((a @ C) @ bank["Wo"].astype(np.float64))
                j = t % K
                C[j] = emb[tok[t]]; Km[j] = k; filled[j] = True
            if t in pos:
                s2 = np.sqrt(np.mean(hs ** 2) + 1e-8)
                u = hs / s2 * p["gain_ro"]
                if tie:
                    lg = (u @ p["Wp"]) @ emb.T
                else:
                    lg = u @ p["Wa"] + p["ba"]
                if "Wd" in p:
                    lg = lg + np.maximum(emb[tok[t]] @ p["Wd"], 0.0) @ emb.T
                lg = lg.copy()
                lg[UNK] = -1e9
                tgt = int(tok[t + 1])
                if tgt != UNK:
                    hit += int(lg.argmax() == tgt); tot += 1
        return 100.0 * hit / max(tot, 1)

    print("checkpoint: %s   tie=%s  K=%d  params H=%d" % (os.path.basename(ck), tie, K, H))
    print("same %d windows for both arms, scored positions %d..%d" % (NWIN, pos[0], pos[-1]))
    print()
    print("%-6s %-10s %-10s %-9s" % ("win", "trainer", "evaluator", "diff"))
    dT, dE, diffs = [], [], []
    for i in wins:
        a = arm_T(i); b = arm_E(i)
        dT.append(a); dE.append(b); diffs.append(b - a)
        print("%-6d %-10s %-10s %+.2f" % (i % 100000, "%.2f%%" % a, "%.2f%%" % b, b - a))
    mT, mE, md = float(np.mean(dT)), float(np.mean(dE)), float(np.mean(diffs))
    print()
    print("mean trainer %.2f%%   mean evaluator %.2f%%   mean diff %+.2f   sd of diff %.2f" % (mT, mE, md, float(np.std(diffs))))
    same_sign = all(d > 0 for d in diffs) or all(d < 0 for d in diffs)
    print("P1 identical windows -> agree within 0.5 points: %s (diff %+.2f)" % ("MET" if abs(md) <= 0.5 else "NOT met", md))
    print("P2 disagreement is systematic on every window: %s" % ("YES" if same_sign and abs(md) > 0.5 else "no"))
    print("FALSIFIER (agreement within 0.5) : %s" % ("FIRED - the gap is window selection" if abs(md) <= 0.5 else "did not fire - the gap is in the forward pass"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1] if len(sys.argv) > 1 else P + "/lens/runs/chat/scan12_r090_6k_ep6000.npz"))
