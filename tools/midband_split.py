ROOT = os.path.dirname(os.path.abspath(__file__))  # resolved from this file; no machine path
"""WHY does the r21-500 band score 8.13% when the top-20 band scores 31.87%?

That gap is the biggest measured headroom in this project: 36.08% of scored positions sit in the r21-500 band and contribute only 2.93 of
the ~17 points the bands account for, while the top-20 band (45.31% of positions) contributes 14.44. Moving the mid band to 20% would add
about +4.3 points overall - more than every memory experiment today combined.

Before designing a repair I want to know WHICH failure this is, because the two candidates need opposite fixes:
  (A) FREQUENCY BIAS - the model defaults to a frequent token whenever it is unsure. Then the loss/readout is dominated by the top-20 band
      (45% of positions) and the fix is about how the mid band is weighted or read, not about capacity.
  (B) READOUT RESOLUTION - the state does not separate mid-frequency tokens well enough, so the answer is a NEAR MISS (another mid-frequency
      token). Then the fix is capacity/embedding geometry: wider embedding space, or a readout that is not forced through the tied table.

This measures which one, per position, from a checkpoint - no training, one pass.

PREDICTIONS, WRITTEN BEFORE RUNNING (on the 6000-step checkpoint `win6koff_K0_ep6000.npz`):
  P1 on r21-500 targets the prediction is a TOP-20 token in more than 50% of cases  -> frequency bias dominates
  P1b (added) accuracy falls monotonically across sub-bands 21-50 > 50-100 > 100-250 > 250-500, and the top-20 default rate rises monotonically
      across the same sub-bands. If both are flat, the band is homogeneous and splitting it buys nothing.
  P2 of the remaining cases, the prediction is another r21-500 token in more than 70% -> the rest are near misses
  P3 when the model is wrong, the CORRECT token is often inside its top-100 (median rank below 100) -> the information is present in the
     state and the argmax is the problem, which points at calibration rather than capacity
FALSIFIER: if the wrong predictions are spread across the whole vocabulary rather than concentrated in the top-20 or the same band, then
  neither bias nor near-miss explains it and the failure is readout resolution across the whole table - which changes the repair completely.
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
OUT = P + "/lens/runs/MIDBAND-DIAG.txt"


def main(ck):
    words = json.load(open(W + "/vocab_v12000.json"))
    UNK = words.index("<unk>") if "<unk>" in words else 0
    V = len(words)
    cnt = np.load(P + "/lens/runs/token_counts_v12000.npy")
    order = np.argsort(-cnt)
    rank_of = np.empty(V, dtype=np.int64)
    rank_of[order] = np.arange(V)

    ids = np.load(W + "/ids_v12000.npy", mmap_mode="r")
    N = len(ids)
    hi = N - 500_000
    z = np.load(ck, allow_pickle=False)
    p = {k: z[k].astype(np.float64) for k in z.files if not k.startswith("bank_") and k != "__meta__"}
    K = 0
    H = p["Wh"].shape[0] if "Wh" in p else p["Wh1"].shape[0]
    emb = p["emb"]
    tie = "Wa" not in p

    # DRAW SEED (2026-11-20 10:17). Hardcoded 4242 meant every "re-draw" silently re-measured the SAME windows: I set DRAW_SEED=777 last wake, the tool
    # ignored it, and both checkpoints returned identical numbers - which is what exposed it. It is now read from the environment AND printed with the
    # results, so a reader can always see which draw produced a number.
    DRAW_SEED = int(os.environ.get("DRAW_SEED", "4242"))
    print("  DRAW_SEED=%d  (windows are drawn with this seed; same seed = same windows, paired)" % DRAW_SEED)
    rr = np.random.default_rng(DRAW_SEED)
    rows = []          # (target rank, pred rank, rank of target inside the model's own ordering)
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
                o = np.argsort(-lg)
                pred = int(o[0])
                pos_of_tgt = int(np.where(o == tgt)[0][0]) + 1
                rows.append((rank_of[tgt], rank_of[pred], pos_of_tgt))

    a = np.asarray(rows, dtype=np.int64)
    tr, pr, tpos = a[:, 0], a[:, 1], a[:, 2]
    # SUB-BAND SPLIT: is the 480-token "mid" band one population or several?
    print("  sub-band split (targets by frequency rank):")
    print("    %-10s %-8s %-14s %-14s" % ("sub-band", "n", "accuracy", "predicts top-20"))
    subs = ((20, 50), (50, 100), (100, 250), (250, 500))
    prev = None
    for lo, up in subs:
        sel = (tr >= lo) & (tr < up)
        if not sel.any():
            print("    %-10s %-8s (no positions)" % ("%d-%d" % (lo, up), 0)); continue
        acc = 100.0 * (pr[sel] == tr[sel]).mean()
        top = 100.0 * (pr[sel] < 20).mean()
        print("    %-10s %-8d %-14s %-14s" % ("%d-%d" % (lo, up), int(sel.sum()), "%.2f%%" % acc, "%.2f%%" % top))
    mid = (tr >= 20) & (tr < 500)
    n = int(mid.sum())
    hits = int((pr[mid] == tr[mid]).sum())

    pred_top20 = float(100.0 * ((pr[mid] < 20)).mean()) if n else float("nan")
    wrong = mid & (pr != tr)
    nw = int(wrong.sum())
    near = float(100.0 * ((pr[wrong] >= 20) & (pr[wrong] < 500)).mean()) if nw else float("nan")
    med_rank = float(np.median(tpos[mid])) if n else float("nan")
    in100 = float(100.0 * (tpos[mid] <= 100).mean()) if n else float("nan")

    lines = []
    def out(s):
        lines.append(s); print(s, flush=True)

    out("MID-BAND DIAGNOSTIC  %s" % os.path.basename(ck))
    out("  windows %d, scored positions %d, of which r21-500: %d" % (NWIN, len(a), n))
    out("  r21-500 accuracy: %.2f%%   top-20 accuracy: %.2f%%"
        % (100.0 * hits / max(n, 1), 100.0 * (pr[tr < 20] == tr[tr < 20]).mean()))
    out("")
    out("  P1 prediction is a TOP-20 token when the target is r21-500 : %.2f%%  -> %s"
        % (pred_top20, "MET (frequency bias)" if pred_top20 > 50 else "NOT met"))
    out("  P2 of the wrong ones, prediction is also r21-500           : %.2f%%  -> %s"
        % (near, "MET (near miss)" if near > 70 else "NOT met"))
    out("  P3 median rank of the CORRECT token in the model's ordering : %.0f  (top-100 hit rate %.2f%%)  -> %s"
        % (med_rank, in100, "MET (info present, argmax wrong)" if med_rank < 100 else "NOT met"))
    spread = float(np.std(np.log10(np.maximum(pr[wrong], 1)))) if nw else float("nan")
    out("  spread of wrong predictions (sd of log10 predicted rank)    : %.3f" % spread)
    out("  FALSIFIER: %s" % ("FIRED - wrong predictions are spread widely, so this is readout resolution across the whole table"
                            if spread > 1.0 and pred_top20 < 50 else "did not fire"))
    open(OUT, "w").write("\n".join(lines) + "\n")
    out("")
    out("  written to %s" % OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1] if len(sys.argv) > 1 else P + "/lens/runs/chat/win6koff_K0_ep6000.npz"))
