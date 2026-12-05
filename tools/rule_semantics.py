#!/usr/bin/env python3
"""Are the rules MEANINGFUL, or only readable? Measure every rule against the data.

The causal test showed the answer layer listens to the concepts (43.2% of answers flip when one is forced), but the printed
reasons were nonsense conjunctions: "window contains <unk> AND window contains '}'". A rule like that is readable in FORM
(two named concepts and a weight) and empty in CONTENT (the two concepts have nothing to do with each other, and their
conjunction explains nothing about the next word).

This tool puts a number on that. For every rule it reports
  - its two wired concepts (from the structural mask saved with the model)
  - how often it fires on held-out windows and how hard it can push an answer (its influence)
  - the co-occurrence of its two concepts in TRAINING data, as lift and PMI in bits, with the raw counts
and then asks the question that matters: do the influential rules join concepts that actually travel together?

Selection and statistics use the TRAIN split only; influence and firing are measured on held-out.
"""
import os, sys, json
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "lens", "scripts"))
os.environ.setdefault("CHAT_DATA_DIR", os.path.join(ROOT, "data", "chat", "prepared_mix_ctrl_honest"))
import chat_data as cd

WIN = 32
TRAIN_N = 20000
HELD_N = 3000

def main():
    ck = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "lens", "runs", "rules_v1.npz")
    d = np.load(ck, allow_pickle=True)
    print("checkpoint: %s" % ck)
    names = [str(x) for x in d["names"]]
    ids = np.asarray(d["ids"], dtype=np.int64)
    keep = json.load(open(os.path.join(ROOT, "lens", "runs", "honest_concepts.json")))["keep"]
    emb = np.asarray(d["emb"]); Wc = np.asarray(d["Wc"]); bc = np.asarray(d["bc"])
    Wr = np.asarray(d["Wr"]); br = np.asarray(d["br"]); Ar = np.asarray(d["Ar"])
    with open(os.path.join(os.environ["CHAT_DATA_DIR"], "vocab_v12000.json"), "r", encoding="utf-8") as f:
        v = json.load(f)
    itos = [None] * (max(v.values()) + 1) if isinstance(v, dict) else list(v)
    if isinstance(v, dict):
        for tok, i in v.items():
            itos[int(i)] = tok
    stoi = {t: i for i, t in enumerate(itos) if t is not None}
    digit = np.asarray([stoi[x] for x in "0123456789" if x in stoi], dtype=np.int64)
    sym = np.asarray([stoi[c] for c in ",.?!:;'\"-()[]{}<>/*+=`_@#$%&|~^" if c in stoi], dtype=np.int64)
    start, end, unk = stoi.get("<|im_start|>", -1), stoi.get("<|im_end|>", -1), stoi.get("<unk>", 0)
    extra = [lambda X: np.isin(X[:, -1], sym).astype(np.float32),
             lambda X: np.isin(X[:, -1], digit).astype(np.float32),
             lambda X: (X[:, -1] == stoi.get("?", -1)).astype(np.float32),
             lambda X: (X[:, -1] == stoi.get(".", -1)).astype(np.float32),
             lambda X: (X == start).any(axis=1).astype(np.float32) if start >= 0 else np.zeros(len(X), np.float32),
             lambda X: (X == end).any(axis=1).astype(np.float32) if end >= 0 else np.zeros(len(X), np.float32),
             lambda X: (np.isin(X, sym).sum(axis=1) >= 3).astype(np.float32),
             lambda X: (X[:, 1:] == X[:, :-1]).any(axis=1).astype(np.float32),
             lambda X: (X == unk).any(axis=1).astype(np.float32),
             lambda X: (X[:, -1] == X[:, -2]).astype(np.float32)]

    # Choose the label builder from the checkpoint's OWN concept names, so an analysis cannot silently score a model
    # against a concept set it was not trained on.
    sys.path.insert(0, os.path.join(ROOT, "lens", "scripts"))
    import train_rules as TR
    pair_names, pair_fns = TR.pair_concepts(stoi)
    facet_names, facet_fns = TR.facet_concepts(stoi, itos)
    if names == facet_names[:len(names)]:
        pair_names, pair_fns, is_pair = facet_names, facet_fns, True
        setname = "FACET (shape/content/position/earlier)"
    elif names == pair_names[:len(names)]:
        is_pair = True
        setname = "PAIR/positional"
    else:
        is_pair = False
        setname = "token-presence + positional (SEL slice)"

    def labels(X):
        if is_pair:
            out = np.zeros((len(X), len(names)), dtype=np.float32)
            for k, fn in enumerate(pair_fns[:len(names)]):
                out[:, k] = fn(X)
            return out
        full = np.zeros((len(X), len(ids) + len(extra)), dtype=np.float32)
        for j, tt in enumerate(ids):
            full[:, j] = (X == tt).any(axis=1)
        for k, fn in enumerate(extra):
            full[:, len(ids) + k] = fn(X)
        return full[:, keep]

    split = np.asarray(np.load(os.path.join(os.environ["CHAT_DATA_DIR"], "split_matched_v1.npy")))
    dd = cd.build()
    Xtr, _ = cd.make_windows(dd["ids"], dd["bounds"], split, WIN, which=0, max_windows=TRAIN_N, seed=21)
    Xtr = np.asarray(Xtr, dtype=np.int64)
    Ltr = labels(Xtr)
    Xva, yva = cd.make_windows(dd["ids"], dd["bounds"], split, WIN, which=1, max_windows=HELD_N, seed=4)
    Xva = np.asarray(Xva, dtype=np.int64); yva = np.asarray(yva, dtype=np.int64)
    print("train windows %d (statistics) | held-out windows %d (influence)" % (len(Xtr), len(Xva)))
    print("label set: %s" % setname)

    C = Ltr.shape[1]
    pc = np.clip(Ltr.mean(axis=0), 1e-6, 1 - 1e-6)
    joint = (Ltr.T @ Ltr) / len(Ltr)
    lift = np.zeros((C, C)); pmi = np.zeros((C, C)); cnt = np.zeros((C, C), dtype=int)
    for i in range(C):
        for j in range(C):
            pij = joint[i, j]
            cnt[i, j] = int(round(pij * len(Ltr)))
            lift[i, j] = pij / (pc[i] * pc[j])
            pmi[i, j] = np.log2(max(lift[i, j], 1e-9))
    print("\nconcept co-occurrence on TRAIN (lift); 1.0 means independent")
    print("%-34s %s" % ("", "  ".join("c%-5d" % k for k in range(C))))
    for i in range(C):
        print("%-34s %s" % (names[i][:34], "  ".join("%5.2f " % lift[i, j] for j in range(C))))

    pooled = np.concatenate([emb[Xva].mean(axis=1), emb[Xva[:, -1]]], axis=1)
    Cv = np.clip(1.0 / (1.0 + np.exp(-(pooled @ Wc + bc))), 1e-6, 1 - 1e-6)
    R = np.maximum(Cv @ Wr + br, 0.0)
    L = R @ Ar
    P = np.exp(L - L.max(axis=1, keepdims=True)); P /= P.sum(axis=1, keepdims=True)
    base = L.argmax(axis=1)
    acc = 100.0 * float((base == yva).mean())
    print("\nmodel held-out accuracy here: %.2f%%" % acc)

    print("\n%-8s %-9s %-7s %-9s %s" % ("rule", "fires%", "push", "pair lift", "reads"))
    rows = []
    for r in range(Wr.shape[1]):
        wires = np.where(np.abs(Wr[:, r]) > 1e-12)[0]
        if len(wires) < 2:
            continue
        fire = 100.0 * float((R[:, r] > 0).mean())
        push = float(R[:, r].mean() * np.linalg.norm(Ar[r]))
        i, j = int(wires[0]), int(wires[1])
        rows.append((r, fire, push, lift[i, j], pmi[i, j], cnt[i, j], names[i], names[j]))
    rows.sort(key=lambda t: -t[2])
    for t in rows[:14]:
        print("%-8d %8.1f%% %7.3f %9.2f   %s AND %s"
              % (t[0], t[1], t[2], t[3], t[6][:30], t[7][:30]))

    infl = np.array([t[2] for t in rows]); lf = np.array([t[3] for t in rows])
    def pearson(a, b):
        return float(((a - a.mean()) * (b - b.mean())).sum() / (np.sqrt(((a - a.mean()) ** 2).sum() * ((b - b.mean()) ** 2).sum()) + 1e-12))
    print("\nrules with 2 wires: %d of %d" % (len(rows), Wr.shape[1]))
    print("correlation rule influence vs pair lift: pearson %+.3f" % pearson(infl, lf))
    ind = [t for t in rows if abs(t[3] - 1.0) < 0.15]
    print("rules reading two INDEPENDENT concepts (lift 0.85-1.15): %d of %d" % (len(ind), len(rows)))
    top = rows[:20]
    print("of the 20 most influential rules, %d read independent concepts" % sum(1 for t in top if abs(t[3] - 1.0) < 0.15))
    print("median lift across all rules: %.2f   median |PMI|: %.3f bits"
          % (float(np.median(lf)), float(np.median(np.abs([t[4] for t in rows])))))
    np.savez(os.path.join(ROOT, "lens", "runs", "rule_semantics.npz"),
             rules=np.array([t[0] for t in rows]), fires=np.array([t[1] for t in rows]),
             push=infl, lift=lf, pmi=np.array([t[4] for t in rows]), counts=np.array([t[5] for t in rows]))
    print("\nsaved lens/runs/rule_semantics.npz")

if __name__ == "__main__":
    main()
