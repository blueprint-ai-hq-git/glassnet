"""Same cell as lens/calc_add.py, ONE VARIABLE CHANGED: the train/test split.

calc_add.py trained on digits 0-6 and tested on digits 7-9, which demands extrapolation to symbols it never saw at all. It reached
55.00% exact and its failures were every column receiving a carry while showing an unseen digit. I then tried a scaled numeric
digit representation on the theory that representation was the cause: 52.33% exact, WORSE, falsifier fired, hypothesis closed.

So the next suspect is the split, not the cell. Here the cell is unchanged (one-hot, hand-written gradients, verified to 1.06e-09)
and it trains on ALL digits 0-9, but on a random HALF of all 10,000 sums. The other half is never seen. That asks the honest
question for a computation path: can it produce a sum it has never been shown, using the carry rule?

PREDICTION: exact match on the 5,000 never-seen sums >= 90.00%.
FALSIFIER: < 70.00% means the cell does not generalise even when every digit has been seen, so the carry mechanism itself is broken
and the two-column wiring is the next suspect.
"""
import os
import sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from lens.calc_add import init_params, loss_and_grads, predict, gradient_check

def train_pairsplit(steps=8000, lr=0.5, seed=0, log_every=2000):
    rng = np.random.default_rng(seed)
    p = init_params(seed=seed, dtype=np.float32)
    # every sum from 0+0 to 99+99, split by PAIR not by digit
    all_a = np.repeat(np.arange(100), 100)
    all_b = np.tile(np.arange(100), 100)
    perm = rng.permutation(len(all_a))
    half = len(all_a) // 2
    tr, te = perm[:half], perm[half:]
    ta, tb, ea, eb = all_a[tr], all_b[tr], all_a[te], all_b[te]
    g = np.random.default_rng(seed + 7)
    for s in range(1, steps + 1):
        idx = g.integers(0, len(ta), 4096)
        loss, grads = loss_and_grads(p, ta[idx], tb[idx])
        for k in p:
            p[k] -= lr * grads[k].astype(p[k].dtype)
        if s % log_every == 0:
            tr_acc = (predict(p, ta[:1024], tb[:1024]) == ta[:1024] + tb[:1024]).mean()
            ex_acc = (predict(p, ea, eb) == ea + eb).mean()
            print("step %5d  loss %.5f  seen-pairs exact %.2f%%  UNSEEN-pairs exact %.2f%%" % (s, loss, 100 * tr_acc, 100 * ex_acc))
    pred = predict(p, ea, eb)
    exact = float((pred == ea + eb).mean())
    print("\nFINAL  exact on %d never-seen sums: %.2f%%   [digit-split one-hot: 55.00%%; numeric: 52.33%%]" % (len(ea), 100 * exact))
    miss = np.where(pred != ea + eb)[0]
    if len(miss):
        print("FINAL  first 5 misses: " + ", ".join("%d+%d said %d" % (ea[i], eb[i], pred[i]) for i in miss[:5]))
    else:
        print("FINAL  zero misses on the held-out half")
    np.savez(os.path.join(ROOT, "lens", "runs", "calc_pairsplit.npz"), **p)
    return exact

if __name__ == "__main__":
    if not gradient_check():
        sys.exit(1)
    train_pairsplit(int(sys.argv[1]) if len(sys.argv) > 1 else 8000)
