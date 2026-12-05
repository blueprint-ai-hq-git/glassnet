"""Cluster-robust confidence intervals for the delayed-recall comparison.

WHY THIS EXISTS. The published comparison in docs/history/DEMAND-MAKES-MEMORY.md quotes "8.67% vs 6.59%, +2.08 points, roughly 6 SE". That standard error treated all 6552 scored
positions as independent. They are not: the 64 scored positions inside one window share a recurrent state and a bank state, so they are strongly correlated, and the independent
unit is the WINDOW, not the position. With only 104 windows, the honest interval is wider than a binomial SE on 6552 suggests.

This recomputes the comparison with the window as the unit of resampling:
  per window w:  hit rate of the model, hit rate of the same-window constant baseline
  bootstrap:      resample the 104 windows with replacement, recompute both rates, keep the difference
  report:         mean difference, 95% percentile interval, and the fraction of resamples on the wrong side of zero

If the interval includes zero, the published claim needs correcting on the page.
"""
import sys, os, json, numpy as np
P = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, P); sys.path.insert(0, P + "/lens")

W = P + "/data/chat/prepared_mix_ctrl_honest"
CHUNK, SCORE = 128, 64
DELAY = int(os.environ.get("DELAY", "16"))
NCHUNK = int(os.environ.get("EVAL_CHUNKS", "104"))

words = json.load(open(W + "/vocab_v12000.json"))
UNK = words.index("<unk>")
ids = np.load(W + "/ids_v12000.npy", mmap_mode="r")
hi = len(ids) - 500000


def per_window(ck, n=NCHUNK, delay=DELAY):
    z = np.load(ck, allow_pickle=False)
    p = {k: z[k].astype(np.float64) for k in z.files if k != "__meta__"}
    H = p["Wh"].shape[0]
    rr = np.random.default_rng(4242)      # identical windows for every checkpoint
    arms, consts = [], []
    for _ in range(n):
        i = int(rr.integers(hi, len(ids) - CHUNK - 2))
        tok = np.asarray(ids[i:i + CHUNK], dtype=np.int64)
        h = np.zeros(H)
        M = np.zeros((p["mem_decay"].shape[0], H)) if "mem_decay" in p else None
        hits, tgt = 0, []
        for t in range(CHUNK - 1):
            h = np.tanh(p["emb"][tok[t]] @ p["Wx"] + h @ p["Wh"] + p["b"])
            if M is not None:
                q = h @ p["mem_Wq"]; s = (q @ M.T) / np.sqrt(H)
                e = np.exp(s - s.max()); a = e / e.sum(); read = a @ M
                h = h + np.tanh(read @ p["mem_Wo"])
                M = p["mem_decay"][:, None] * M + np.outer(a, np.tanh(h @ p["mem_Wk"]))
            if t >= CHUNK - SCORE:
                s2 = np.sqrt(np.mean(h ** 2) + 1e-8)
                lg = ((h / s2) * p["gain_ro"]) @ p["Wa"] + p["ba"]
                if "Wd" in p:
                    lg = lg + np.maximum(p["emb"][tok[t]] @ p["Wd"], 0.0) @ p["emb"].T
                lg = lg.copy(); lg[UNK] = -1e9
                j = t + 1 - delay
                if j >= 0:
                    tgt.append(int(tok[j])); hits += int(int(lg.argmax()) == tok[j])
        arms.append(hits / max(1, len(tgt)))
        vals, cnts = np.unique(np.asarray(tgt), return_counts=True)
        consts.append(cnts.max() / max(1, len(tgt)))
    return np.array(arms), np.array(consts)


def boot(diff, n=10000, seed=0):
    rr = np.random.default_rng(seed)
    idx = rr.integers(0, len(diff), size=(n, len(diff)))
    means = diff[idx].mean(axis=1)
    return means.mean(), np.percentile(means, 2.5), np.percentile(means, 97.5), float((means <= 0).mean())


if __name__ == "__main__":
    paths = sys.argv[1:]
    store = {}
    for ck in paths:
        a, c = per_window(ck)
        store[os.path.basename(ck)] = (a, c)
        print("%-28s delayed %.2f%%  same-window const %.2f%%  (mean over %d windows)" % (os.path.basename(ck), 100 * a.mean(), 100 * c.mean(), len(a)))
    print()
    print("window is the unit of resampling: %d windows, 10000 bootstrap resamples" % len(next(iter(store.values()))[0]))
    for name, (a, c) in store.items():
        d = a - c
        m, lo, hi_, pneg = boot(d)
        print("%-28s vs its own constant baseline: %+.2f points  95%% CI [%+.2f, %+.2f]  P(wrong side)=%.3f  %s"
              % (name, 100 * d.mean(), 100 * lo, 100 * hi_, pneg, "RESOLVABLE" if lo > 0 or hi_ < 0 else "NOT RESOLVABLE"))
    names = list(store)
    if len(names) >= 2:
        d = store[names[0]][0] - store[names[1]][0]
        m, lo, hi_, pneg = boot(d)
        # the label names the SECOND file passed, not the string "no-bank": this comparison is used for arm-vs-base as well as arm-vs-control,
        # and a fixed label misdescribed the pairing when the base checkpoint was the reference
        print("%-28s vs %-28s %+.2f points  95%% CI [%+.2f, %+.2f]  P(wrong side)=%.3f  %s"
              % (names[0], names[1], 100 * d.mean(), 100 * lo, 100 * hi_, pneg, "RESOLVABLE" if lo > 0 or hi_ < 0 else "NOT RESOLVABLE"))
