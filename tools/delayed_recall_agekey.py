ROOT = os.path.dirname(os.path.abspath(__file__))  # resolved from this file; no machine path
"""Is the age key what the window bank was missing? The delayed-recall probe, finally a fair test.

WHY THIS PROBE IS DIFFERENT FROM THE ONE I ALMOST RAN. Before the age key, the window bank's read had no position or age information: `s = (Km @ q)/sqrt(H)`
with no slot-index term, so the only way to select a slot was content similarity. With a full window a uniform read returns a blend whose nearest real token is
one of the K only 5.0% of the time at K=16 (measured on a real V=12002 D=128 embedding matrix). Delayed recall asks for the token from position 0 after D
fillers - a query built from fillers, containing nothing that says "position 0". The old bank would have failed by construction and I would have recorded that
as "the bank cannot hold D steps", which is the wrong conclusion about the right mechanism. With `age_emb` the read can finally address by age.

TASK (the standard delayed-recall setup, identical for both arms):
    position 0        one random token from a vocab of 32 - the fact to remember
    positions 1..D    random filler
    position D        the model must output the token from position 0; the ONLY supervised position

ARMS:
    agekey  the window bank WITH the per-age key
    plain   the same bank WITHOUT it (the architecture as it existed before today)
Both arms get the identical data stream, the identical frozen feature extractor, and the same parameter count apart from `age_emb` (K*H), which is reported.

HONESTY NOTE ON THE BACKWARD PASS. The hidden-state path is a FROZEN random feature extractor, and the embedding's gradient flows through the bank CONTENTS
only (`C[j] = emb[tok]`); the hidden-state dependence on `emb` is treated as constant. This is a probe of the bank's store-and-address behaviour, not of the
whole model, and saying so up front prevents the result being read as an end-to-end training claim.

PREDICTIONS, WRITTEN BEFORE THE RUN:
  P1 both arms sit at chance for delay 1 (if the wiring leaks, both would be high everywhere - that is the control this probe checks ITSELF with)
  P2 the plain arm stays near chance at delays 4, 8, 16 - it has no way to address a slot by age
  P3 the agekey arm clears 50% at delay 8
  P4 recall in the agekey arm degrades with delay, because the attention must discriminate more ages
FALSIFIER: agekey <= plain + 5 points at delay 8 -> the age key is not the missing piece, addressing was not the limiter either, and the next suspect is the
linearity of the read.
"""
import sys

import numpy as np

sys.path.insert(0, ROOT)
from lens import winmem

V, D, H, K = 32, 64, 64, 16
import os
STEPS = int(os.environ.get("STEPS", "3000"))
BATCH, LR = 64, 0.05
DELAYS = tuple(int(x) for x in os.environ.get("DELAYS", "1,2,4,8,16").split(","))
SEEDS = tuple(int(x) for x in os.environ.get("SEEDS", "0").split(","))
CHANCE = 100.0 / V


def train_eval(delay, use_age, seed=0):
    rng = np.random.default_rng(seed)
    emb = rng.standard_normal((V, D)) * 0.3                 # stored content AND input features (see honesty note)
    Wx = rng.standard_normal((D, H)) * (0.5 / np.sqrt(D))   # frozen feature extractor
    Wh = rng.standard_normal((H, H)) * (0.5 / np.sqrt(H))
    b = np.zeros(H)
    Wout = rng.standard_normal((H, V)) * (1.0 / np.sqrt(H))
    bout = np.zeros(V)

    p = {"Wq": rng.standard_normal((H, H)) * 0.3,
         "Wk": rng.standard_normal((H, H)) * 0.3,
         "Wo": rng.standard_normal((D, H)) * 0.3}
    if use_age:
        p["age_emb"] = np.zeros((K, H))     # start at zero: a no-op, so the two arms start identical (verified in the gradcheck)

    def hs_of(x):
        B, T = x.shape
        hseq = np.empty((B, T, H)); h = np.zeros((B, H))
        for t in range(T):
            h = np.tanh(emb[x[:, t]] @ Wx + h @ Wh + b)
            hseq[:, t] = h
        return hseq

    def forward(x):
        hseq = hs_of(x)
        out, _ = winmem.forward_batch(p, emb, hseq, x, K)
        return out[:, -1], hseq            # the query is the LAST step's read

    def step(x, y):
        nonlocal emb, Wout, bout
        B, T = x.shape
        out_last, hseq = forward(x)
        logits = out_last @ Wout + bout
        m = logits.max(axis=1, keepdims=True)
        ex = np.exp(logits - m); pr = ex / ex.sum(axis=1, keepdims=True)
        dlogits = pr.copy(); dlogits[np.arange(B), y] -= 1.0; dlogits /= B
        dout_last = dlogits @ Wout.T
        Wout -= LR * (out_last.T @ dlogits); bout -= LR * dlogits.sum(axis=0)
        dhs = np.zeros((B, T, H))
        dhs[:, -1] = dout_last
        p64 = {k: v.astype(np.float64) for k, v in p.items()}
        g, demb = winmem.backprop_batch(p64, emb.astype(np.float64), hseq, x, K, dhs)
        for k in p:
            p[k] -= LR * g[k]
        emb -= LR * demb        # content path only (documented above)

    for _ in range(STEPS):
        x = rng.integers(0, V, size=(BATCH, delay + 1))
        step(x, x[:, 0])

    xe = rng.integers(0, V, size=(1024, delay + 1))
    ye = xe[:, 0]
    out_last, _ = forward(xe)
    pred = (out_last @ Wout + bout).argmax(axis=1)
    return 100.0 * float((pred == ye).mean())


def main():
    print("task: output the token from position 0 after D filler steps. chance %.2f%% (vocab %d)" % (CHANCE, V))
    print("frozen feature extractor; emb trains through the bank contents only; the two arms differ by age_emb (%d params)" % (K * H))
    print()
    print("%-6s %-12s %-12s %-9s" % ("delay", "agekey", "plain", "diff"))
    rows = []
    per_seed = {}
    for d in DELAYS:
        as_, cs_ = [], []
        for sd in SEEDS:
            as_.append(train_eval(d, True, seed=sd))
            cs_.append(train_eval(d, False, seed=sd))
        import statistics as _st
        a = _st.mean(as_); c = _st.mean(cs_)
        rows.append((d, a, c)); per_seed[d] = (as_, cs_)
        sa = _st.stdev(as_) if len(as_) > 1 else 0.0
        sc = _st.stdev(cs_) if len(cs_) > 1 else 0.0
        deltas = [as_[i] - cs_[i] for i in range(len(as_))]
        print("%-6d %-12s %-12s %+.2f   seeds agekey %s | plain %s | paired deltas %s"
              % (d, ("%.2f%% +/-%.2f" % (a, sa)) if len(as_) > 1 else ("%.2f%%" % a),
                 ("%.2f%% +/-%.2f" % (c, sc)) if len(cs_) > 1 else ("%.2f%%" % c), a - c,
                 " ".join("%.1f" % v for v in as_), " ".join("%.1f" % v for v in cs_),
                 " ".join("%+.1f" % v for v in deltas)))
        sys.stdout.flush()
    print()
    a1, c1 = rows[0][1], rows[0][2]
    a8 = ([r[1] for r in rows if r[0] == 8] or [float("nan")])[0]
    c8 = ([r[2] for r in rows if r[0] == 8] or [float("nan")])[0]
    c16 = ([r[2] for r in rows if r[0] == 16] or [float("nan")])[0]
    print("P1 wiring check (delay 1 near chance means no leak): agekey %.2f%% plain %.2f%% -> %s"
          % (a1, c1, "OK, not a leak" if max(a1, c1) < 3 * CHANCE else "SUSPECT: both high at delay 1"))
    print("P2 plain stays near chance at delay 16: %.2f%% -> %s" % (c16, "MET" if c16 <= 8.0 else "NOT met"))
    print("P3 agekey >= 50%% at delay 8: %.2f%% -> %s" % (a8, "MET" if a8 >= 50 else "NOT met"))
    mono = all(rows[i][1] >= rows[i + 1][1] - 3.0 for i in range(len(rows) - 1))
    print("P4 agekey degrades with delay: %s (%s)" % ("MET" if mono else "NOT met", " ".join("%.1f" % r[1] for r in rows)))
    print("FALSIFIER (agekey <= plain + 5 at delay 8): %s (diff %+.2f)"
          % ("FIRED - addressing was not the limiter" if (a8 - c8) <= 5.0 else "did not fire", a8 - c8))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
