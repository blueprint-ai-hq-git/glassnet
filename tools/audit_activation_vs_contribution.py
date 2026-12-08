#!/usr/bin/env python3
"""How often does a concept look loud but say nothing? - the activation-vs-contribution audit.

WHY. The demo (demo/explain.py) exposed the hole by eye: mentions_sport read 0.9878 and contains_profanity 0.9995 on a sentence about the weather,
while several of those concepts contributed 0.0000 to the word chosen. A reader who looks at ACTIVATION is therefore misled. This turns that anecdote
into numbers, so the fix has a baseline to beat and the public page can state the size of the problem instead of a single embarrassing example.

Definitions, fixed here BEFORE measuring:
  loud        a concept whose activation at a position is >= 0.90
  silent      a concept whose |activation x weight| for the chosen word is < 1% of that word's largest single contribution
  misleading  a concept that is loud AND silent at the same position: it looks like it decided something and did not
The headline figure is the misleading rate: loud-with-no-say divided by loud.
"""
import argparse, json, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "lens"), os.path.join(ROOT, "lens", "scripts")]
DATA = os.path.join(ROOT, "data", "chat", "prepared_bpe")
LOUD = 0.90
SAY = 0.01


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--windows", type=int, default=300)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    import lens, chat_data as cd
    net = lens.load(a.ckpt if os.path.isabs(a.ckpt) else os.path.join(ROOT, a.ckpt), device="cpu")
    W = int(net.W)
    ids = np.asarray(np.load(os.path.join(DATA, "ids_v12000.npy"), mmap_mode="r"))
    bounds = np.load(os.path.join(DATA, "bounds_v12000.npy")); split = np.load(os.path.join(DATA, "split_v12000.npy"))
    X, Y = cd.make_windows(ids, bounds, split, W, which=1, max_windows=a.windows)
    X = np.asarray(X); Y = np.asarray(Y)
    A = np.asarray(net.answer.W.data, dtype=np.float64)
    n_loud = n_mis = 0
    loud_positions = 0
    total_positions = 0
    per_concept_loud = np.zeros(A.shape[0]); per_concept_mis = np.zeros(A.shape[0])
    acc = [0, 0]
    for i in range(0, len(X), 128):
        out = net.forward_arrays(X[i:i + 128])
        C = np.asarray(out["concepts"]); L = np.asarray(out["logits"])
        if C.ndim == 3:
            C = C[:, -1, :]
        if L.ndim == 3:
            L = L[:, -1, :]
        pred = L.argmax(axis=1)
        acc[0] += int((pred == Y[i:i + 128]).sum()); acc[1] += len(pred)
        for b in range(C.shape[0]):
            w = pred[b]
            contrib = np.abs(C[b].astype(np.float64) * A[:, w])
            big = contrib.max() if contrib.size else 0.0
            loud = C[b] >= LOUD
            silent = contrib < SAY * big if big > 0 else np.ones_like(loud)
            total_positions += 1
            if loud.any():
                loud_positions += 1
            n_loud += int(loud.sum())
            n_mis += int((loud & silent).sum())
            per_concept_loud += loud
            per_concept_mis += (loud & silent)
    res = {"checkpoint": os.path.basename(a.ckpt), "windows": int(len(X)), "positions": total_positions,
           "loud_threshold": LOUD, "say_threshold_frac_of_top": SAY,
           "accuracy_on_these_windows": acc[0] / max(acc[1], 1),
           "loud_concept_slots": int(n_loud), "misleading_slots": int(n_mis),
           "position_loud_rate": (n_loud / max(total_positions * A.shape[0], 1)),
           "misleading_rate_of_loud": (n_mis / n_loud if n_loud else None),
           "positions_with_any_loud_concept": loud_positions / max(total_positions, 1),
           "always_loud_concepts": int((per_concept_loud >= 0.9 * total_positions).sum()),
           "concepts_loud_most_of_the_time": int((per_concept_loud >= 0.5 * total_positions).sum())}
    print(json.dumps(res, indent=1))
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
