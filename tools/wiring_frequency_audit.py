#!/usr/bin/env python3
"""WHY DOES A CONCEPT'S WIRING LAND ON "the", "to", "and"? - testing the frequency explanation before believing it.

The census (tools/wire_census.py) measured that only a median 52% of a concept's 20 strongest wires point at a content
word; the rest land on function words and subword fragments. Two explanations are possible and they imply completely
different fixes:

  H-FREQUENCY   the answer layer just spends its largest weights on the tokens that are most frequent in training, because
                that minimises cross-entropy. Then the wiring is not "wrong", it is dominated by frequency, and the fix is a
                reporting/conditioning one (report weights relative to what frequency alone would predict), not a concept fix.
  H-MEANING     the weights really do carry concept-specific meaning and the top words only look generic because a few very
                frequent words sit on top for every concept at once.

This decides between them with numbers:
  1. per-word weight mass      M[v] = sum over concepts |answer.W[:, v]|
  2. per-word training count   f[v] from the TRAIN split only (never val)
  3. rank correlation between the two (Spearman, computed by hand, no scipy)
  4. how much of the total mass sits on the 100 most frequent words, and what share of the vocabulary they are
  5. for each concept, its top-10 words with that word's frequency rank, so "the" at rank 1 is visible rather than argued

If H-FREQUENCY holds, M should rise with f monotonically and the top-100 words should carry a large share of all mass that
is far out of proportion to their number. If it does not hold, the mass is doing something else and the legibility gap has a
different cause.
"""
import argparse, json, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "lens"), os.path.join(ROOT, "lens", "scripts")]
DATA = os.path.join(ROOT, "data", "chat", "prepared_bpe")


def spearman(a, b):
    def rank(x):
        order = np.argsort(x)
        r = np.empty(len(x), dtype=np.float64)
        r[order] = np.arange(1, len(x) + 1)
        xs = x[order]
        i = 0
        while i < len(xs):
            j = i
            while j + 1 < len(xs) and xs[j + 1] == xs[i]:
                j += 1
            if j > i:
                r[order[i:j + 1]] = (i + 1 + j + 1) / 2.0
            i = j + 1
        return r
    ra, rb = rank(a), rank(b)
    ra -= ra.mean(); rb -= rb.mean()
    denom = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / denom) if denom > 0 else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="models/readable_text_13wire_mass90.npz")
    ap.add_argument("--json", default="lens/runs/WIRING-FREQUENCY-AUDIT.json")
    a = ap.parse_args()
    import lens
    net = lens.load(a.ckpt if os.path.isabs(a.ckpt) else os.path.join(ROOT, a.ckpt), device="cpu")
    W = int(net.W)
    ids = np.asarray(np.load(os.path.join(DATA, "ids_v12000.npy"), mmap_mode="r"))
    split = np.load(os.path.join(DATA, "split_v12000.npy"))
    vocab_list = json.load(open(os.path.join(DATA, "vocab_v12000.json")))
    itos = {i: w for i, w in enumerate(vocab_list)}
    V = len(vocab_list)

    # split_v12000 is per-DOCUMENT, so the train portion has to be rebuilt from bounds (an earlier line here indexed the
    # 15.7M-token stream with an 86k-element document mask and died - kept as a note so it is not repeated).
    bounds = np.load(os.path.join(DATA, "bounds_v12000.npy"))
    flat = np.asarray(ids)
    if flat.ndim > 1:
        flat = flat.ravel()
    doc_split = np.asarray(split)
    keep = []
    for d in range(len(doc_split)):
        if doc_split[d] == 0:
            keep.append(flat[bounds[d]:bounds[d + 1]])
    train_ids = np.concatenate(keep) if keep else flat
    freq = np.bincount(train_ids.astype(np.int64), minlength=V).astype(np.float64)

    aW = np.abs(np.asarray(net.answer.W.data, dtype=np.float64))      # (K, V)
    mass = aW.sum(axis=0)                                            # per-word total |weight|

    present = freq > 0
    rho = spearman(mass[present], freq[present])
    order_freq = np.argsort(-freq)
    order_mass = np.argsort(-mass)
    top100 = order_freq[:100]
    share_top100 = float(mass[top100].sum() / mass.sum())
    vocab_share = 100.0 / V

    print("vocabulary %d words, %d seen in training" % (V, int(present.sum())))
    print("Spearman rank correlation between a word's weight mass and its TRAIN frequency: %+.3f" % rho)
    print("the 100 most frequent words are %.2f%% of the vocabulary but carry %.1f%% of all |weight|"
          % (vocab_share, 100 * share_top100))
    print("\n20 words with the largest weight mass, with frequency rank (1 = most frequent in training):")
    freq_rank = {int(w): int(r) + 1 for r, w in enumerate(order_freq)}
    print("  %-14s %10s %8s" % ("word", "mass", "freq rank"))
    for v in order_mass[:20]:
        print("  %-14s %10.2f %8d" % (repr(itos[int(v)])[:14], mass[v], freq_rank.get(int(v), -1)))

    print("\nfor each concept, its 5 strongest words with frequency ranks (a rank of 1 means 'the'):")
    names = [str(c.name) for c in net.concepts]
    shown = {}
    for k, nm in enumerate(names):
        top = np.argsort(-aW[k])[:5]
        shown[nm] = [(itos[int(v)], round(float(aW[k, v]), 2), freq_rank.get(int(v), -1)) for v in top]
    for nm in list(shown)[:8]:
        print("  %-24s %s" % (nm, " ".join("%s(r%d)" % (w, r) for w, _, r in shown[nm])))

    # how much of each concept's mass is on the 100 most frequent words
    fracs = [float(aW[k, top100].sum() / aW[k].sum()) for k in range(aW.shape[0])]
    print("\nshare of each concept's weight that sits on the 100 most frequent words: median %.0f%%, min %.0f%%, max %.0f%%"
          % (100 * np.median(fracs), 100 * min(fracs), 100 * max(fracs)))
    verdict = ("H-FREQUENCY supported: mass tracks frequency" if rho > 0.5 else
               "H-FREQUENCY NOT supported: mass is not simply frequency")
    print("\nVERDICT: " + verdict)

    json.dump({"checkpoint": a.ckpt, "spearman_mass_vs_freq": rho, "share_mass_top100_freq": share_top100,
               "top_words_by_mass": [(itos[int(v)], float(mass[v]), freq_rank.get(int(v), -1)) for v in order_mass[:50]],
               "per_concept_top_words": shown, "per_concept_share_on_top100": fracs, "verdict": verdict},
              open(os.path.join(ROOT, a.json), "w"), indent=1)
    print("wrote", a.json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
