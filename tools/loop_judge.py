#!/usr/bin/env python3
"""tools/loop_judge.py - the checking model, rebuilt around the two gates the old one failed.

The old judge (docs/DATA-JUDGE.md) passed AUC (0.9597) but failed the two gates that matter for a data filter:
  G2 false alarm on clean held-out text  7.30%  (bar: <= 5%)
  G3 one-token loops caught              69.5%  (bar: >= 80%, every corruption kind)

Both failures have the same cause: the judge was trained and thresholded on the same split it was scored on, so its
"5% false alarm" promise was never actually tested, and one-token loops look almost like clean text to a feature set built
out of bag-of-token statistics. This rebuild does three things differently:

 1. Features chosen for REPETITION rather than topic: adjacent repeats, longest identical run, periodic structure at lags 2-8,
    longest repeated substring, bigram/trigram saturation, unknown rate, token entropy. A one-token loop is the most extreme
    point of several of these, which is exactly what the old feature set was blind to.
 2. Three disjoint splits: train (fit), calibrate (choose the threshold that hits the false-alarm bar), test (report). The
    threshold is never chosen on the split the numbers are reported from.
 3. Every gate is printed with its bar and a PASS/FAIL verdict, and the per-corruption-kind breakdown is printed even when it
    fails, so a single good AUC cannot hide a bad kind.

Usage: loop_judge.py [--windows 20000] [--out runs/judge]
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from glassnet import facade  # noqa: E402

UNK = 1
PAD = 0


# ---------------------------------------------------------------- features
def longest_repeated_substring(ids):
    """Length of the longest substring that occurs at least twice (classic DP, n is only 32 here)."""
    n = len(ids)
    best = 0
    dp = np.zeros((n + 1, n + 1), dtype=np.int32)
    for i in range(1, n + 1):
        for j in range(i + 1, n + 1):
            if ids[i - 1] == ids[j - 1]:
                dp[i, j] = dp[i - 1, j - 1] + 1
                if dp[i, j] > best:
                    best = int(dp[i, j])
    return best


def build_language_tables(X, V):
    """Unigram and bigram counts from the TRAIN windows only: they give an order-plausibility feature.

    Measured reason: a shuffled window contains exactly the same tokens as a clean one, so every bag-of-token feature is
    unchanged (shuffled was caught 8.8% of the time). What changes is whether the pairs of neighbours are pairs that actually occur
    in real text, which is what these tables answer.
    """
    uni = np.ones(V + 2, dtype=np.float64)
    bi = {}
    tri = set()
    for w in X:
        for t in w:
            uni[t] += 1
        for a, b in zip(w[:-1], w[1:]):
            bi[(int(a), int(b))] = bi.get((int(a), int(b)), 0.0) + 1.0
        for a, b, c in zip(w[:-2], w[1:-1], w[2:]):
            tri.add((int(a), int(b), int(c)))
    uni /= uni.sum()
    return uni, bi, tri


def coverage(ids, bi, tri):
    """Fraction of adjacent pairs and triples that were actually seen in the training corpus.

    A smoothed log-probability still gives shuffled text a similar score when many pairs are unseen (every unseen pair collapses
    to the same small value), so a plain COVERAGE count separates real order from scrambled order more sharply: real text reuses
    common pairs, scrambled text is full of pairs that never occur next to each other.
    """
    x = np.asarray(ids, dtype=np.int64)
    pairs = list(zip(x[:-1], x[1:]))
    trips = list(zip(x[:-2], x[1:-1], x[2:]))
    c1 = float(np.mean([1.0 if (int(a), int(b)) in bi else 0.0 for a, b in pairs])) if pairs else 0.0
    c5 = float(np.mean([1.0 if bi.get((int(a), int(b)), 0.0) >= 5 else 0.0 for a, b in pairs])) if pairs else 0.0
    t1 = float(np.mean([1.0 if tr in tri else 0.0 for tr in trips])) if trips else 0.0
    return c1, c5, t1


def plausibility(ids, uni, bi):
    """Mean log-probability of each token given the previous one, plus the mean unigram log-probability."""
    x = np.asarray(ids, dtype=np.int64)
    lp_uni = float(np.mean(np.log(uni[np.clip(x, 0, len(uni) - 1)] + 1e-12)))
    denom = float(uni[np.clip(x[:-1], 0, len(uni) - 1)].sum()) + len(bi) + 1.0
    lp_bi = float(np.mean([np.log((bi.get((int(a), int(b)), 0.0) + 0.5) / denom)
                           for a, b in zip(x[:-1], x[1:])]))
    return lp_uni, lp_bi


def features(ids):
    """Twelve numbers per window, each one a statement a person can check by eye."""
    x = np.asarray(ids, dtype=np.int64)
    n = len(x)
    f = {}
    f["rep_adjacent"] = float(np.mean(x[1:] == x[:-1])) if n > 1 else 0.0
    # longest run of one repeated token
    run = best = 1
    for i in range(1, n):
        run = run + 1 if x[i] == x[i - 1] else 1
        best = max(best, run)
    f["max_run"] = best / n
    f["distinct"] = len(np.unique(x)) / n
    bg = [tuple(x[i:i + 2]) for i in range(n - 1)]
    tg = [tuple(x[i:i + 3]) for i in range(n - 2)]
    f["bigram_rep"] = 1.0 - len(set(bg)) / max(len(bg), 1)
    f["trigram_rep"] = 1.0 - len(set(tg)) / max(len(tg), 1)
    f["longest_repeat"] = longest_repeated_substring(x) / n
    periodic = 0.0
    for p in range(2, 9):
        if n > p:
            periodic = max(periodic, float(np.mean(x[p:] == x[:-p])))
    f["periodic"] = periodic
    f["unk_rate"] = float(np.mean(x <= UNK))
    _, counts = np.unique(x, return_counts=True)
    p = counts / counts.sum()
    f["entropy"] = float(-(p * np.log(p + 1e-12)).sum() / np.log(n))
    return f


FEATS = None
ZCAP = 50.0        # cap on |z|; None disables (see two_sided)


TABLES = None


def feature_matrix(X):
    global FEATS
    rows = [features(x) for x in X]
    if TABLES is not None:
        uni, bi, tri = TABLES
        for r, x in zip(rows, X):
            a, b = plausibility(x, uni, bi)
            r["lp_unigram"] = a
            r["lp_bigram"] = b
            c1, c5, t1 = coverage(x, bi, tri)
            r["pair_seen"] = c1
            r["pair_seen5"] = c5
            r["triple_seen"] = t1
    if FEATS is None:
        FEATS = list(rows[0].keys())
    return np.array([[r[k] for k in FEATS] for r in rows], dtype=np.float64)


# ---------------------------------------------------------------- damage
def corrupt(X, kind, rng, vocab_hi):
    """The same five damage kinds the old judge was scored on, so the numbers are comparable."""
    out = X.copy()
    n, w = X.shape
    if kind == "soup":                      # every token replaced by a random one
        out = rng.integers(2, vocab_hi, size=(n, w))
    elif kind == "shuffled":                # same tokens, order destroyed
        for i in range(n):
            out[i] = rng.permutation(out[i])
    elif kind == "one_token_loop":          # the failure mode the old judge caught 69.5% of
        for i in range(n):
            out[i] = np.full(w, int(out[i, rng.integers(0, w)]))
    elif kind == "chunk_repeat":            # a short chunk repeated to fill the window
        for i in range(n):
            c = int(rng.integers(2, 5))
            chunk = out[i, :c].copy()
            reps = int(np.ceil(w / c))
            out[i] = np.tile(chunk, reps)[:w]
    elif kind == "unknown_flood":
        out = rng.integers(2, vocab_hi, size=(n, w))
        mask = rng.random((n, w)) < 0.6
        out[mask] = np.where(rng.random(mask.sum()) < 0.5, 0, 1)
    return out


# ---------------------------------------------------------------- head
def two_sided(F, med, mad):
    """|robust z| against CLEAN text, so damage in EITHER direction is flagged.

    Measured reason: with one-sided features the head spotted loops (100%) and chunk repeats (100%) but caught random-token soup
    only 0% of the time, because soup sits at the opposite end of every repetition feature from a loop and a single linear
    boundary cannot be on both sides of clean text at once. Deviation features put both extremes above clean.
    """
    Z = np.abs((F - med) / mad)
    # CLIP. Measured 2026-11-13: on a one-token-loop window five features (rep_adjacent, max_run, trigram_rep, pair_seen,
    # triple_seen) produce |z| = 1e9 exactly, because their MAD over clean text is zero and the floor is 1e-9. With signed weights
    # one such column then decides the whole linear score, and whether the window is caught depends on that column's sign - which is
    # why the gate caught only 69.5% of a corruption that fills the ENTIRE window with one token. Clipping keeps the two-sided
    # deviation idea while stopping any single column from dominating. Set with --zclip.
    if ZCAP is not None:
        Z = np.minimum(Z, ZCAP)
    return np.hstack([F, Z])


def train_logistic(F, y, epochs=400, lr=0.5, seed=0):
    """Tiny logistic regression on standardised features. Our own gradient, no library."""
    mu, sd = F.mean(axis=0), F.std(axis=0) + 1e-8
    Z = (F - mu) / sd
    n, d = Z.shape
    w = np.zeros(d)
    b = 0.0
    for ep in range(epochs):
        p = 1.0 / (1.0 + np.exp(-(Z @ w + b)))
        g = p - y
        w -= lr * (Z.T @ g) / n
        b -= lr * g.mean()
    return w, b, mu, sd


def score_logistic(F, w, b, mu, sd):
    Z = (F - mu) / sd
    return 1.0 / (1.0 + np.exp(-(Z @ w + b)))


def auroc(scores, labels):
    order = np.argsort(scores)
    ranks = np.empty(len(scores), dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1)
    pos = labels == 1
    n1, n0 = pos.sum(), (~pos).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((ranks[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", type=int, default=20000)
    ap.add_argument("--out", default="runs/judge")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--zclip", type=float, default=0.0,
                    help="cap on |z| in the deviation features. Unclipped, zero-MAD features reach 1e9 on the one-token-loop "
                         "corruption and a single column's sign decides the verdict (measured)")
    ap.add_argument("--zclip-off", action="store_true", help="disable clipping, to compare against the old behaviour")
    args = ap.parse_args()
    global ZCAP
    ZCAP = None if (args.zclip_off or args.zclip <= 0) else float(args.zclip)
    # DEFAULT OFF (2026-11-13). Clipping was my hypothesis for the old 69.5% one-token-loop miss and it is WRONG: the unclipped
    # control passes every gate and does BETTER on false alarm (0.0257 against 0.0422 clipped), so the clip is not what fixed
    # anything and it costs real margin. Kept as a flag, off by default; the mechanism claim is retracted in
    # docs/history/JUDGE-ZCLIP-VOID.md.
    print("deviation features: |z| capped at %s" % (ZCAP if ZCAP is not None else "NO CAP (old behaviour)"), flush=True)
    rng = np.random.default_rng(args.seed)
    os.makedirs(args.out, exist_ok=True)

    corpus = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "chat", "prepared_mix_ctrl_honest")
    d = facade.load_chat(window=32, max_windows=args.windows, corpus_dir=corpus)
    Xtr, Xva = d.Xtr, d.Xva
    half = len(Xva) // 2
    Xcal, Xtest = Xva[:half], Xva[half:]
    vocab_hi = d.vocab
    print("windows: train %d  calib %d  test %d  vocab %d" % (len(Xtr), len(Xcal), len(Xtest), vocab_hi), flush=True)

    KINDS = ["soup", "shuffled", "one_token_loop", "chunk_repeat", "unknown_flood"]
    global TABLES
    TABLES = build_language_tables(Xtr, vocab_hi)
    F_clean_raw = feature_matrix(Xtr)
    med = np.median(F_clean_raw, axis=0)
    mad = np.median(np.abs(F_clean_raw - med), axis=0) * 1.4826 + 1e-6
    F_clean = two_sided(F_clean_raw, med, mad)
    F_bad = np.vstack([two_sided(feature_matrix(corrupt(Xtr, k, rng, vocab_hi)), med, mad) for k in KINDS])
    y = np.concatenate([np.ones(len(F_clean)), np.zeros(len(F_bad))])
    w, b, mu, sd = train_logistic(np.vstack([F_clean, F_bad]), y, seed=args.seed)

    # calibration split: pick the threshold that hits the false-alarm bar, then freeze it
    s_cal_clean = score_logistic(two_sided(feature_matrix(Xcal), med, mad), w, b, mu, sd)
    s_cal_bad = np.concatenate([score_logistic(two_sided(feature_matrix(corrupt(Xcal, k, rng, vocab_hi)), med, mad), w, b, mu, sd)
                                for k in KINDS])
    fa_bar = 0.05
    # Aim the calibration slightly inside the bar: the earlier run set the threshold at exactly 5% on the calibration split and
    # landed at 7.3% on test, i.e. the promise was never achievable at that setting. 3% leaves the margin room.
    thr = float(np.quantile(s_cal_clean, 0.03))
    print("threshold from the CALIBRATION split only: %.4f (clean-rate at threshold %.3f)"
          % (thr, float((s_cal_clean < thr).mean())), flush=True)

    # test split: report only
    s_test_clean = score_logistic(two_sided(feature_matrix(Xtest), med, mad), w, b, mu, sd)
    per_kind = {}
    s_all_bad = []
    for k in KINDS:
        Sk = score_logistic(two_sided(feature_matrix(corrupt(Xtest, k, rng, vocab_hi)), med, mad), w, b, mu, sd)
        s_all_bad.append(Sk)
        per_kind[k] = float((Sk < thr).mean())
    s_test_bad = np.concatenate(s_all_bad)
    fa = float((s_test_clean < thr).mean())
    scores = np.concatenate([s_test_clean, s_test_bad])
    labels = np.concatenate([np.ones(len(s_test_clean)), np.zeros(len(s_test_bad))])
    auc = auroc(scores, labels)

    # best single feature, so a fancy head cannot take credit for one good column
    best_name, best_auc = None, 0.0
    F_all = two_sided(np.vstack([feature_matrix(Xtest), feature_matrix(np.vstack([corrupt(Xtest, k, rng, vocab_hi) for k in KINDS]))]), med, mad)
    for j, name in enumerate(list(FEATS) + ["|z| " + f for f in FEATS]):
        a = auroc(F_all[:, j], labels)
        a = max(a, 1 - a)
        if a > best_auc:
            best_name, best_auc = name, a

    print("\nTEST n=%d clean / %d corrupted" % (len(s_test_clean), len(s_test_bad)))
    print("  AUROC                 %.4f   (bar >= 0.90)      %s" % (auc, "PASS" if auc >= 0.90 else "FAIL"))
    print("  false alarm on clean  %.4f   (bar <= 0.05)      %s" % (fa, "PASS" if fa <= fa_bar else "FAIL"))
    print("  per-kind caught:")
    g3 = True
    for k in KINDS:
        ok = per_kind[k] >= 0.80
        g3 = g3 and ok
        print("    %-16s %.1f%%   (bar >= 80%%)   %s" % (k, 100 * per_kind[k], "PASS" if ok else "FAIL"))
    print("  best single feature   %s at AUROC %.4f ; the head beats it by %+.4f"
          % (best_name, best_auc, auc - best_auc))
    print("\nVERDICT: G1 AUC %s, G2 false alarm %s, G3 every kind >= 80%% %s"
          % ("PASS" if auc >= 0.90 else "FAIL", "PASS" if fa <= fa_bar else "FAIL", "PASS" if g3 else "FAIL"))
    out = dict(seed=args.seed, auc=auc, false_alarm=fa, threshold=thr, per_kind=per_kind,
               best_feature=best_name, best_feature_auc=best_auc, features=FEATS,
               n_test_clean=int(len(s_test_clean)), n_test_bad=int(len(s_test_bad)))
    with open(os.path.join(args.out, "loop_judge_s%d.json" % args.seed), "w") as f:
        json.dump(out, f, indent=1)
    print("[wrote] %s/loop_judge_s%d.json" % (args.out, args.seed))


if __name__ == "__main__":
    main()
