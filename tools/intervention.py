#!/usr/bin/env python3
"""CAUSAL test of the readable path: does forcing a concept actually change the answer?

Everything measured so far about concepts is a CORRELATION - a neuron predicts its own label better than any other label.
That does not establish that the answer layer USES the concept, which is the whole claim behind explain(). So this tool
intervenes: it sets one concept neuron to 0 or 1, recomputes the rules and the answer logits with the saved weights, and
measures whether the model's answer changes.

Three outputs:
  1. per concept: honesty (balanced accuracy, recomputed here) beside its CAUSAL influence (how often forcing it flips the
     argmax answer, and the mean KL between answer distributions)
  2. the correlation between honesty and influence. If honest concepts are causally ignored, the readable story the model
     tells is not the reason it answers.
  3. a readable explanation for sample windows, built only from numbers in the forward pass: which rules fired, which
     concepts those rules connect, and what each rule contributed to the answer.

Read-only: loads the saved checkpoint and the held-out split, writes one npz.
"""
import os, sys, json
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "lens", "scripts"))
os.environ.setdefault("CHAT_DATA_DIR", os.path.join(ROOT, "data", "chat", "prepared_mix_ctrl_honest"))
import chat_data as cd

CKPT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "lens", "runs", "rules_v1.npz")  # never hardcode: an
# analysis that silently reads the wrong checkpoint is indistinguishable from a result
WIN, MAXW = 32, 2000

def vocab():
    with open(os.path.join(os.environ["CHAT_DATA_DIR"], "vocab_v12000.json"), "r", encoding="utf-8") as f:
        v = json.load(f)
    if isinstance(v, dict):
        itos = [None] * (max(v.values()) + 1)
        for tok, i in v.items():
            itos[int(i)] = tok
        return itos
    return list(v)

def main():
    d = np.load(CKPT, allow_pickle=True)
    names = [str(x) for x in d["names"]]
    ids = np.asarray(d["ids"], dtype=np.int64)
    try:
        keep = json.load(open(os.path.join(ROOT, "lens", "runs", "honest_concepts.json")))["keep"]
    except Exception:
        keep = None
    emb = np.asarray(d["emb"]); Wc = np.asarray(d["Wc"]); bc = np.asarray(d["bc"])
    Wr = np.asarray(d["Wr"]); br = np.asarray(d["br"]); Ar = np.asarray(d["Ar"])
    itos = vocab(); stoi = {t: i for i, t in enumerate(itos) if t is not None}
    print("checkpoint %s  accuracy %.2f%%  concepts %d  rules %d  vocab %d"
          % (CKPT, float(d["acc"]), len(names), Wr.shape[1], Ar.shape[1]))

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

    # derive the label set from the checkpoint's OWN concept names, so a model is never scored against concepts it was not
    # trained on (the same rule the other analysis tools follow)
    sys.path.insert(0, os.path.join(ROOT, "lens", "scripts"))
    import train_rules as TR
    _fn, _ff = TR.facet_concepts(stoi, itos)
    _pn, _pf = TR.pair_concepts(stoi)
    _fby = {n: f for n, f in zip(_fn, _ff)}
    if all(n in _fby for n in names):
        extra, ids, keep, mode = [_fby[n] for n in names], [], None, "FACET"
    elif names == _pn[:len(names)]:
        extra, ids, keep, mode = _pf[:len(names)], [], None, "PAIR"
    else:
        mode = "SEL/token"
    print("label set: %s" % mode)

    def labels(X):
        if mode == "FACET":
            out = np.zeros((len(X), len(names)), dtype=np.float32)
            for k, fx in enumerate(extra):
                out[:, k] = fx(X)
            return out
        if mode == "PAIR":
            out = np.zeros((len(X), len(names)), dtype=np.float32)
            for k, fx in enumerate(extra):
                out[:, k] = fx(X)
            return out
        full = np.zeros((len(X), len(ids) + len(extra)), dtype=np.float32)
        for j, tt in enumerate(ids):
            full[:, j] = (X == tt).any(axis=1)
        for k, fx in enumerate(extra):
            full[:, len(ids) + k] = fx(X)
        return full[:, keep]

    split = np.asarray(np.load(os.path.join(os.environ["CHAT_DATA_DIR"], "split_matched_v1.npy")))
    dd = cd.build()
    X, y = cd.make_windows(dd["ids"], dd["bounds"], split, WIN, which=1, max_windows=MAXW, seed=3)
    X = np.asarray(X, dtype=np.int64); y = np.asarray(y, dtype=np.int64)
    pooled = np.concatenate([emb[X].mean(axis=1), emb[X[:, -1]]], axis=1)
    C = np.clip(1.0 / (1.0 + np.exp(-(pooled @ Wc + bc))), 1e-6, 1 - 1e-6)

    def answer(Cmat):
        R = np.maximum(Cmat @ Wr + br, 0.0)
        return R, R @ Ar

    R0, L0 = answer(C)
    base = L0.argmax(axis=1)
    acc = 100.0 * float((base == y).mean())
    print("held-out windows %d, model accuracy here %.2f%%" % (len(X), acc))
    lab = labels(X)
    prev = lab.mean(axis=0)

    def softmax(z):
        z = z - z.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)
    P0 = softmax(L0)

    rows = []
    for k, nm in enumerate(names):
        for mode, val in (("off", 0.0), ("on", 1.0)):
            Cm = C.copy(); Cm[:, k] = val
            _, L1 = answer(Cm)
            P1 = softmax(L1)
            flip = 100.0 * float((L1.argmax(axis=1) != base).mean())
            kl = float((P0 * (np.log(P0 + 1e-12) - np.log(P1 + 1e-12))).sum(axis=1).mean())
            rows.append((nm, mode, flip, kl))
        pred = (C[:, k] > 0.5).astype(np.float64)
        l = lab[:, k]
        tpr = float((pred * l).sum() / max(l.sum(), 1)); tnr = float(((1 - pred) * (1 - l)).sum() / max((1 - l).sum(), 1))
        rows.append((nm, "honesty", 100.0 * 0.5 * (tpr + tnr), 100.0 * float(prev[k])))

    print("\n%-40s %9s %12s %9s %9s" % ("concept", "honesty", "flip if ON", "flip OFF", "mean KL(ON)"))
    for k, nm in enumerate(names):
        h = [r for r in rows if r[0] == nm and r[1] == "honesty"][0]
        on = [r for r in rows if r[0] == nm and r[1] == "on"][0]
        off = [r for r in rows if r[0] == nm and r[1] == "off"][0]
        print("%-40s %8.1f%% %11.1f%% %8.1f%% %9.4f" % (nm, h[2], on[2], off[2], on[3]))

    hon = np.array([r[2] for r in rows if r[1] == "honesty"])
    inf = np.array([r[2] for r in rows if r[1] == "on"])
    def pearson(a, b):
        a = np.asarray(a, float); b = np.asarray(b, float)
        return float(((a - a.mean()) * (b - b.mean())).sum() / (np.sqrt(((a - a.mean()) ** 2).sum() * ((b - b.mean()) ** 2).sum()) + 1e-12))
    print("\nmean honesty %.1f%%   mean flip-if-ON %.1f%%" % (hon.mean(), inf.mean()))
    print("correlation honesty vs causal influence: pearson %+.3f  (n=%d concepts)" % (pearson(hon, inf), len(hon)))
    most = int(np.argmax(inf)); least = int(np.argmin(inf))
    print("most causal : %-38s flip %.1f%%  honesty %.1f%%" % (names[most], inf[most], hon[most]))
    print("least causal: %-38s flip %.1f%%  honesty %.1f%%" % (names[least], inf[least], hon[least]))

    print("\n=== what the model says, and why, for 3 held-out windows ===")
    for i in range(3):
        top = np.argsort(-L0[i])[:3]
        fired = np.where(R0[i] > 0)[0]
        order = fired[np.argsort(-(R0[i][fired] * np.abs(Ar[fired, base[i]])))] if len(fired) else []
        print("\nwindow %d: last 8 tokens %r" % (i, [str(itos[t]).strip()[:12] for t in X[i, -8:]]))
        print("  answer '%s'  (true '%s')  scores: %s" % (str(itos[base[i]]).strip()[:16], str(itos[y[i]]).strip()[:16],
              ", ".join("%s %.2f" % (str(itos[t]).strip()[:10], L0[i, t]) for t in top)))
        for ridx in list(order)[:3]:
            wires = np.argsort(-np.abs(Wr[:, ridx]))[:2]
            print("  rule #%-3d fires at %.3f -> pushes '%s' by %+.2f  (reads %s)"
                  % (ridx, R0[i, ridx], str(itos[base[i]]).strip()[:10], R0[i, ridx] * Ar[ridx, base[i]],
                     " and ".join(names[w] for w in wires)))
        if len(order) == 0:
            print("  no rule fired for this window")

    np.savez(os.path.join(ROOT, "lens", "runs", "intervention.npz"), names=np.asarray(names), honesty=hon,
             flip_on=inf, flip_off=np.array([r[2] for r in rows if r[1] == "off"]),
             kl_on=np.array([r[3] for r in rows if r[1] == "on"]), accuracy=acc)
    print("\nsaved lens/runs/intervention.npz")

if __name__ == "__main__":
    main()
