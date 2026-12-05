#!/usr/bin/env python3
"""explain() by MEASUREMENT, not by weight storytelling.

Why this exists: on a TIED model every rule's answer row is the sum of its concepts' rows, so rules are redundant by
construction (measured: median per-rule ablation loss 0.000 on every seed). A rule-based explanation would therefore name a
part that is not necessary. The honest explanation for these models is at CONCEPT level, and it should be measured per
decision rather than read off the weights:

    for the words this window actually contains / the concepts that are actually true,
    turn each one off, and report exactly how much the predicted word's score changes.

That is a causal attribution of ONE decision. It also reports how much of the decision is explained by the individual
concept effects versus their interaction, so the reader can see whether the parts add up.
"""
import os, sys, json
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "lens", "scripts"))
os.environ.setdefault("CHAT_DATA_DIR", os.path.join(ROOT, "data", "chat", "prepared_mix_ctrl_honest"))
import chat_data as cd
import train_rules as TR

WIN, N_WIN = 32, 2000

def main():
    ck = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "lens", "runs", "rules_distinct_s0.npz")
    d = np.load(ck, allow_pickle=True)
    names = [str(x) for x in d["names"]]
    emb = np.asarray(d["emb"]); Wc = np.asarray(d["Wc"]); bc = np.asarray(d["bc"])
    Wr = np.asarray(d["Wr"]); br = np.asarray(d["br"]); Ar = np.asarray(d["Ar"])
    with open(os.path.join(os.environ["CHAT_DATA_DIR"], "vocab_v12000.json"), "r", encoding="utf-8") as f:
        v = json.load(f)
    itos = list(v) if isinstance(v, list) else [None] * (max(v.values()) + 1)
    if isinstance(v, dict):
        for tok, i in v.items():
            itos[int(i)] = tok
    stoi = {t: i for i, t in enumerate(itos) if t is not None}
    fnames, ffns = TR.facet_concepts(stoi, itos)
    by = {n: f for n, f in zip(fnames, ffns)}
    missing = [n for n in names if n not in by]
    if missing:
        print("REFUSING: concepts not in the facet set: %s" % missing[:3]); sys.exit(2)
    fns = [by[n] for n in names]
    print("checkpoint %s   accuracy %.2f%%   concepts %d   rules %d"
          % (os.path.basename(ck), float(d["acc"]), len(names), Wr.shape[1]))

    split = np.asarray(np.load(os.path.join(os.environ["CHAT_DATA_DIR"], "split_matched_v1.npy")))
    dd = cd.build()
    X, y = cd.make_windows(dd["ids"], dd["bounds"], split, WIN, which=1, max_windows=N_WIN, seed=17)
    X = np.asarray(X, dtype=np.int64); y = np.asarray(y, dtype=np.int64)
    pooled = np.concatenate([emb[X].mean(axis=1), emb[X[:, -1]]], axis=1)
    C = 1.0 / (1.0 + np.exp(-np.clip(pooled @ Wc + bc, -60, 60)))

    def logits(Cm):
        R = np.maximum(Cm @ Wr + br, 0.0)
        return R @ Ar, R

    L0, R0 = logits(C)
    pred = L0.argmax(axis=1)
    acc = 100.0 * float((pred == y).mean())
    print("held-out sample %d windows, accuracy here %.2f%%" % (len(X), acc))

    # additivity check: sum of individual concept effects vs switching all of them off
    base = L0[np.arange(len(X)), pred]
    indiv = np.zeros(len(X))
    for k in range(len(names)):
        Cm = C.copy(); Cm[:, k] = 0.0
        Lk, _ = logits(Cm)
        indiv += Lk[np.arange(len(X)), pred] - base
    Call = np.zeros_like(C); Lall, _ = logits(Call)
    total = Lall[np.arange(len(X)), pred] - base
    print("additivity: mean individual-effect sum %+.3f, effect of switching ALL concepts off %+.3f" % (indiv.mean(), total.mean()))

    print("\n=== measured explanations for 3 held-out windows ===")
    for i in range(3):
        top = np.argsort(-L0[i])[:3]
        print("\nwindow: last 8 tokens %r" % [str(itos[t]).strip()[:12] for t in X[i, -8:]])
        print("  said '%s' (true '%s')  scores: %s"
              % (str(itos[pred[i]]).strip()[:14], str(itos[y[i]]).strip()[:14],
                 ", ".join("%s %.2f" % (str(itos[t]).strip()[:10], L0[i, t]) for t in top)))
        true_conc = [k for k in range(len(names)) if C[i, k] > 0.5]
        if not true_conc:
            print("  no concept is true in this window")
            continue
        eff = []
        for k in true_conc:
            Cm = C[i:i + 1].copy(); Cm[0, k] = 0.0
            Lk, _ = logits(Cm)
            eff.append((Lk[0, pred[i]] - L0[i, pred[i]], k))
        eff.sort()
        for delta, k in eff[:4]:
            nm = names[k]
            Cm = C[i:i + 1].copy(); Cm[0, k] = 0.0
            Lk, _ = logits(Cm)
            mover = int(np.argmax(Lk[0] - L0[i]))
            print("  turning OFF %-34s lowers '%s' by %+6.2f   (it instead favours '%s' by %+.2f)"
                  % (nm, str(itos[pred[i]]).strip()[:10], -delta,
                     str(itos[mover]).strip()[:10], float(Lk[0, mover] - L0[i, mover])))

if __name__ == "__main__":
    main()
