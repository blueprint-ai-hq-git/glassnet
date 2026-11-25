"""INSTRUMENT-FIRST PROBE: how many steps does task A need before it is MASTERED?

The forgetting run was void because task A sat at 23.0% held-out when task B started. You cannot measure forgetting of a
skill that was never learned. This probe measures the step budget honestly before the real experiment is re-run, so the
forgetting test runs against a mastered skill instead of a half-trained one.

Reports TRAIN and HELD accuracy together, so under-fitting (learns nothing) is never confused with poor generalisation
(learned but does not transfer).

Prediction written before running: held-out exact-match rises past 90% somewhere between 8,000 and 32,000 steps at lr 0.05
with V=14 D=32 H=256. If it is still under 50% at 32,000 steps the architecture or the parallel-three-digit readout is the
problem, not the step budget.
"""
import time
import numpy as np
from exp_forgetting import Net, split_pairs, train, xp, V, D, H

print("=== MASTERY PROBE: how long until task A is actually learned? %s ===" % time.strftime("%H:%M:%S"))
rng = np.random.default_rng(1234)
A_tr, A_he = split_pairs("+", 4000, 400, rng)
chunks = [4000, 4000, 8000, 8000, 8000]
marks, done = [], 0
net = Net(seed=7)
t0 = time.time()
for ch in chunks:
    train(net, A_tr, ch, rng)
    done += ch
    tr_acc = net.accuracy(A_tr[:1000])
    he_acc = net.accuracy(A_he)
    print("  steps %6d  train %5.1f%%  held %5.1f%%   %.0fs" % (done, 100 * tr_acc, 100 * he_acc, time.time() - t0), flush=True)
    marks.append((done, tr_acc, he_acc))
    if he_acc >= 0.95:
        print("\n  MASTERY at %d steps (held %.1f%%) - use this budget for the forgetting experiment" % (done, 100 * he_acc))
        break
else:
    print("\n  NOT MASTERED by %d steps: at %.1f%% held. The readout predicts 3 digits IN PARALLEL from 5 operand tokens," 
          " which may be the limit rather than the step budget." % (done, 100 * marks[-1][2]))
