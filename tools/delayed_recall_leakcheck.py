"""Decide the open SUSPECT flag left by tools/delayed_recall_agekey.py.

THE FLAG. That probe's own wiring check P1 was written as "both arms sit near chance at delay 1; if both are high
everywhere the wiring leaks". It measured 100.00% / 100.00% at delay 1 and printed SUSPECT
(lens/runs/AGEKEY-PROBE.txt). Nobody resolved it, so the probe's headline numbers (agekey 83.20% vs plain 19.82% at
delay 8) have carried an unanswered objection ever since: maybe the answer is reaching the head by a shortcut and
the delay-8 contrast means nothing.

WHAT THIS MEASURES, and nothing else. Two memory-ablated arms on the identical task, data stream, seeds and step
count, differing from the working arm by exactly one thing:

  nobank        the bank's read is removed: out = hseq[:, -1]. The head sees only the current filler's features,
                so the answer is information-theoretically absent. Must sit at chance.
  randcontent   the bank reads a real window, but filled with random tokens independent of x[:, 0] (the hidden
                features stay the real ones). Must sit at chance.

If both ablations sit at chance at delays 1 and 2 while the working arms were at 100.00% / 99.90%, then the delay-1
ceiling came from the bank delivering the stored token, and P1's ceiling was a mis-specified check, not a leak.
If either ablation scores well above chance, the shortcut is real and the probe's headline numbers must be withdrawn.

This does NOT re-open or re-score P1. P1 as written stays failed; this says what the failure means.
"""
import os
import sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "lens"))

import lens.winmem as winmem

V, D, H, K = 32, 64, 64, 16
STEPS = int(os.environ.get("STEPS", "3000"))
BATCH, LR = 64, 0.05
DELAYS = tuple(int(x) for x in os.environ.get("DELAYS", "1,2").split(","))
SEEDS = tuple(int(x) for x in os.environ.get("SEEDS", "0").split(","))
CHANCE = 100.0 / V


def train_eval(delay, mode, seed=0):
    """mode: 'nobank' | 'randcontent'. Working arm 'bank' is not retrained here; it is read from AGEKEY-PROBE.txt."""
    rng = np.random.default_rng(seed)
    emb = rng.standard_normal((V, D)) * 0.3
    Wx = rng.standard_normal((D, H)) * (0.5 / np.sqrt(D))
    Wh = rng.standard_normal((H, H)) * (0.5 / np.sqrt(H))
    b = np.zeros(H)
    Wout = rng.standard_normal((H, V)) * (1.0 / np.sqrt(H))
    bout = np.zeros(V)

    p = {"Wq": rng.standard_normal((H, H)) * 0.3,
         "Wk": rng.standard_normal((H, H)) * 0.3,
         "Wo": rng.standard_normal((D, H)) * 0.3}
    # age_emb present and zero, exactly as the working arm starts, so the only difference is the ablation
    p["age_emb"] = np.zeros((K, H))

    def hs_of(x):
        B, T = x.shape
        hseq = np.empty((B, T, H))
        h = np.zeros((B, H))
        for t in range(T):
            h = np.tanh(emb[x[:, t]] @ Wx + h @ Wh + b)
            hseq[:, t] = h
        return hseq

    def window_for(x):
        if mode == "randcontent":
            return rng.integers(0, V, size=x.shape)
        return x

    def forward(x, want_bank):
        hseq = hs_of(x)
        if mode == "nobank":
            return hseq[:, -1], hseq, None        # no bank read at all: no gradient path to p
        out, _ = winmem.forward_batch(p, emb, hseq, window_for(x), K)
        return out[:, -1], hseq, window_for(x)

    def step(x, y):
        nonlocal emb, Wout, bout
        B, T = x.shape
        out_last, hseq, win = forward(x, True)
        logits = out_last @ Wout + bout
        m = logits.max(axis=1, keepdims=True)
        ex = np.exp(logits - m)
        pr = ex / ex.sum(axis=1, keepdims=True)
        dlogits = pr.copy()
        dlogits[np.arange(B), y] -= 1.0
        dlogits /= B
        dout_last = dlogits @ Wout.T
        Wout -= LR * (out_last.T @ dlogits)
        bout -= LR * dlogits.sum(axis=0)
        if mode == "nobank":
            # gradient reaches only emb through the frozen feature extractor (emb also IS the input feature table)
            dhs = np.zeros((B, T, H))
            dhs[:, -1] = dout_last
            dfeat = np.zeros((B, T, D))
            for t in range(T):
                dfeat[:, t] = dhs[:, t] * (1.0 - hseq[:, t] ** 2) @ Wx.T
            np.add.at(emb, x.ravel(), dfeat.reshape(-1, D) * -LR)
            return
        dhs = np.zeros((B, T, H))
        dhs[:, -1] = dout_last
        p64 = {k: v.astype(np.float64) for k, v in p.items()}
        g, demb = winmem.backprop_batch(p64, emb.astype(np.float64), hseq, win, K, dhs)
        for k in p:
            p[k] -= LR * g[k]
        emb -= LR * demb

    for _ in range(STEPS):
        x = rng.integers(0, V, size=(BATCH, delay + 1))
        step(x, x[:, 0])

    xe = rng.integers(0, V, size=(1024, delay + 1))
    ye = xe[:, 0]
    out_last, _, _ = forward(xe, False)
    pred = (out_last @ Wout + bout).argmax(axis=1)
    return 100.0 * float((pred == ye).mean())


def main():
    print("leak check for the delayed-recall probe. chance %.2f%% (vocab %d). steps %d." % (CHANCE, V, STEPS))
    print("reference (working arm, same data/seed, lens/runs/AGEKEY-PROBE.txt): delay 1 agekey 100.00% plain 100.00%,"
          " delay 2 agekey 99.90% plain 99.71%")
    print()
    print("%-6s %-13s %-13s" % ("delay", "nobank", "randcontent"))
    import statistics as st
    worst = 0.0
    confounded, clean = [], []
    for d in DELAYS:
        nb = [train_eval(d, "nobank", sd) for sd in SEEDS]
        rc = [train_eval(d, "randcontent", sd) for sd in SEEDS]
        mn, mr = st.mean(nb), st.mean(rc)
        worst = max(worst, mn, mr)
        flag = "CONFOUNDED" if max(mn, mr) > 3 * CHANCE else "clean"
        (confounded if flag == "CONFOUNDED" else clean).append(d)
        print("%-6d %-13s %-13s %s" % (d, "%.2f%%" % mn, "%.2f%%" % mr, flag))
        sys.stdout.flush()
    # PER-DELAY verdict: a single line for the whole run is how a 92.97% delay-1 leak got reported as "no leak".
    print()
    print("ceiling %.2f%% (3x chance %.2f%%)" % (3 * CHANCE, CHANCE))
    print("confounded delays (answer reachable WITHOUT the bank): %s"
          % (", ".join(map(str, confounded)) if confounded else "none"))
    print("clean delays (bank is the only route): %s"
          % (", ".join(map(str, clean)) if clean else "none"))
    print("=> numbers at a CONFOUNDED delay say nothing about the bank; numbers at a CLEAN delay do.")
    print("LEAKCHECK COMPLETE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
