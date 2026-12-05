#!/usr/bin/env python3
"""FULL concept table: the label check the Phase 2 brief asks for, for all 36 concepts.

The training script only prints the five weakest concepts, so the complete "does each neuron really fire on its named
concept" answer has never existed as a file. This produces it, plus two things a single accuracy number cannot show:

  1. balanced accuracy and prevalence for every concept, so a dead neuron (50%) and a rare concept are distinguishable
  2. a CROSS-FIRING check: for every concept neuron, which OTHER concept's label it predicts better than its own. That is
     the "sanity test that shows when a neuron secretly detects something else" from the brief.

Read-only: loads the saved checkpoint and the held-out split, writes no model files.
"""
import os, sys, json
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "lens", "scripts"))
os.environ.setdefault("CHAT_DATA_DIR", os.path.join(ROOT, "data", "chat", "prepared_mix_ctrl_honest"))
import chat_data as cd

CKPT = os.path.join(ROOT, "lens", "runs", "rules_v1.npz")
WIN, MAXW = 32, 4000

def build_labels(X, ids, extra):
    L = np.zeros((len(X), len(ids) + len(extra)), dtype=np.float32)
    for j, t in enumerate(ids):
        L[:, j] = (X == t).any(axis=1)
    for k, fn in enumerate(extra):
        L[:, len(ids) + k] = fn(X)
    return L

def predicates(stoi):
    digit = np.asarray([stoi[d] for d in "0123456789" if d in stoi], dtype=np.int64)
    sym = np.asarray([stoi[c] for c in ",.?!:;'\"-()[]{}<>/*+=`_@#$%&|~^" if c in stoi], dtype=np.int64)
    start, end, unk = stoi.get("<|im_start|>", -1), stoi.get("<|im_end|>", -1), stoi.get("<unk>", 0)
    fns = [
        ("last token is punctuation",          lambda X: np.isin(X[:, -1], sym).astype(np.float32)),
        ("last token is a digit",              lambda X: np.isin(X[:, -1], digit).astype(np.float32)),
        ("last token is '?'",                  lambda X: (X[:, -1] == stoi.get("?", -1)).astype(np.float32)),
        ("last token is '.'",                  lambda X: (X[:, -1] == stoi.get(".", -1)).astype(np.float32)),
        ("window contains <|im_start|>",       lambda X: (X == start).any(axis=1).astype(np.float32) if start >= 0 else np.zeros(len(X), np.float32)),
        ("window contains <|im_end|>",         lambda X: (X == end).any(axis=1).astype(np.float32) if end >= 0 else np.zeros(len(X), np.float32)),
        ("window has 3+ punctuation tokens",   lambda X: (np.isin(X, sym).sum(axis=1) >= 3).astype(np.float32)),
        ("window has adjacent duplicate tokens", lambda X: (X[:, 1:] == X[:, :-1]).any(axis=1).astype(np.float32)),
        ("window contains <unk>",              lambda X: (X == unk).any(axis=1).astype(np.float32)),
        ("last two tokens are identical",      lambda X: (X[:, -1] == X[:, -2]).astype(np.float32)),
    ]
    return [f for _, f in fns], [n for n, _ in fns]

def main():
    d = np.load(CKPT, allow_pickle=True)
    names = [str(x) for x in d["names"]]
    ids = np.asarray(d["ids"], dtype=np.int64)
    Wc, bc = d["Wc"], d["bc"]
    acc, acc_abl, cacc_saved = float(d["acc"]), float(d["acc_ablation"]), d["concept_acc"]
    with open(os.path.join(os.environ["CHAT_DATA_DIR"], "vocab_v12000.json"), "r", encoding="utf-8") as f:
        v = json.load(f)
    if isinstance(v, dict):
        itos = [None] * (max(v.values()) + 1)
        for tok, i in v.items():
            itos[int(i)] = tok
    else:
        itos = list(v)
    stoi = {t: i for i, t in enumerate(itos) if t is not None}
    extra, extra_names = predicates(stoi)
    expected = list(names[:len(ids)]) + extra_names
    if names != expected:
        print("NAME MISMATCH - refusing to label concepts with the wrong predicates")
        for a, b in zip(names, expected):
            if a != b:
                print("  checkpoint: %-40s | tool: %s" % (a, b))
        sys.exit(2)
    print("checkpoint: %s" % CKPT)
    print("params: emb %s  Wc %s  Wr %s  Ar %s" % (d["emb"].shape, Wc.shape, d["Wr"].shape, d["Ar"].shape))
    print("saved token accuracy %.2f%%   ablation %.2f%%   saved concept mean %.2f%%"
          % (acc, acc_abl, 100.0 * np.mean(cacc_saved)))

    split = np.asarray(np.load(os.path.join(os.environ["CHAT_DATA_DIR"], "split_matched_v1.npy")))
    dd = cd.build()
    X, y = cd.make_windows(dd["ids"], dd["bounds"], split, WIN, which=1, max_windows=MAXW, seed=2)
    X = np.asarray(X, dtype=np.int64)
    print("held-out windows: %d" % len(X))

    prev = np.zeros(Wc.shape[1]); tp = np.zeros(Wc.shape[1]); pos = np.zeros(Wc.shape[1])
    tn = np.zeros(Wc.shape[1]); neg = np.zeros(Wc.shape[1]); act = np.zeros(Wc.shape[1])
    CROSS = np.zeros((Wc.shape[1], Wc.shape[1]))     # CROSS[i,j] = how well neuron i predicts label j
    for i in range(0, len(X), 200):
        xb = X[i:i + 200]
        last = np.asarray(d["emb"])[xb[:, -1]]
        mean = np.asarray(d["emb"])[xb].mean(axis=1)
        pooled = np.concatenate([mean, last], axis=1)
        s = 1.0 / (1.0 + np.exp(-(pooled @ Wc + bc)))
        pred = (s > 0.5).astype(np.float64)
        lab = build_labels(xb, ids, extra)
        tp += (pred * lab).sum(0); pos += lab.sum(0)
        tn += ((1 - pred) * (1 - lab)).sum(0); neg += (1 - lab).sum(0)
        prev += lab.sum(0); act += s.sum(0)
        # cross-firing: balanced agreement of every neuron with every label
        for j in range(lab.shape[1]):
            CROSS[:, j] += pred.T @ lab[:, j] * 2.0 + (1 - pred).T @ (1 - lab[:, j]) * 2.0
    tpr = np.divide(tp, pos, out=np.full_like(tp, 0.5), where=pos > 0)
    tnr = np.divide(tn, neg, out=np.full_like(tn, 0.5), where=neg > 0)
    bal = 100.0 * 0.5 * (tpr + tnr)
    prev = 100.0 * prev / len(X); act = act / (len(X) / 200.0) / 200.0
    CROSS = 100.0 * 0.5 * CROSS / len(X)

    order = np.argsort(bal)
    print("\n%-40s %9s %10s %7s %7s" % ("concept", "balanced", "preval%%", "recall+", "mean act"))
    for j in order:
        print("%-40s %8.1f%% %9.1f%% %6.1f%% %7.3f" % (names[j], bal[j], prev[j], 100.0 * tpr[j], act[j]))
    print("\nmean balanced %.1f%%   min %.1f%%   max %.1f%%" % (bal.mean(), bal.min(), bal.max()))

    def pearson(a, b):
        a = np.asarray(a, float); b = np.asarray(b, float)
        return float(((a - a.mean()) * (b - b.mean())).sum() / (np.sqrt(((a - a.mean()) ** 2).sum() * ((b - b.mean()) ** 2).sum()) + 1e-12))
    def rank(v):
        return np.argsort(np.argsort(np.asarray(v, float))).astype(float)
    print("prevalence vs honesty: pearson %+.3f   spearman %+.3f   (n=%d concepts)"
          % (pearson(prev, bal), pearson(rank(prev), rank(bal)), len(bal)))

    print("\nCROSS-FIRING: neurons that predict SOMEONE ELSE'S label better than their own")
    found = 0
    for i in range(len(names)):
        own = CROSS[i, i]
        j = int(np.argmax(np.where(np.arange(len(names)) == i, -1, CROSS[i, :])))
        if CROSS[i, j] > own + 2.0:
            found += 1
            print("  %-38s own %5.1f%%  but %-34s %5.1f%%  (+%.1f)"
                  % (names[i], own, names[j], CROSS[i, j], CROSS[i, j] - own))
    print("  neurons secretly tracking another concept (by >2 points): %d of %d" % (found, len(names)))
    np.savez(os.path.join(ROOT, "lens", "runs", "concept_table.npz"),
             names=np.asarray(names), balanced=bal, prevalence=prev, tpr=tpr, tnr=tnr, act=act, cross=CROSS)
    print("\nsaved lens/runs/concept_table.npz")

if __name__ == "__main__":
    main()
