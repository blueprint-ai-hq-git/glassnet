# REWIRE PROOF: cut one wire and check the model's behaviour moves EXACTLY where the reading says.
#
# This is the experiment behind the word "rewirable". Transparency that only lets you LOOK is a dashboard;
# the claim here is that the wiring is arithmetic, so editing it changes behaviour predictably - and
# unpredictably nothing.
#
# Method, on the smallest model that shows it (1,203 parameters, trained in under a second):
#   1. train a readable model on a rule a person can check;
#   2. record what it answers on every window;
#   3. DELETE ONE WIRE - set the weight from concept `contains_7` into the answer class `3` to zero;
#   4. re-run the same windows and classify each prediction as:
#        EXPECTED-TO-CHANGE : the concept was firing AND the model had answered 3
#        MUST-NOT-CHANGE    : the concept was silent, or the model had answered something else
#   5. report both counts. A rewiring claim is only true if MUST-NOT-CHANGE is zero - and if the
#      EXPECTED-TO-CHANGE set actually moved, otherwise the wire did nothing.
import numpy as np
import lens

rng = np.random.default_rng(0)
X = rng.integers(0, 12, size=(4000, 8))
y = np.where((X == 7).any(axis=1), 3, 9)
concepts = lens.concepts_from_words(X, [7, 3, 9])
net = lens.Net(vocab=12, concepts=concepts, d=32, window=8, lam_concept=1.0)
lens.train(net, X, y, epochs=10)

names = [c.name for c in net.concepts]
k = names.index("contains_7")
before = np.asarray(net.forward_arrays(X)["logits"]).argmax(1)
h = np.asarray(net.forward_arrays(X)["concepts"])
fires = h[:, k] > 0.5

print("wire to cut: concept %d (%s) -> answer class 3" % (k, names[k]))
print("  weight before : %+.6f" % net.answer.W.data[k, 3])

# ---- the edit itself: one number in the answer matrix, nothing else touched
net.answer.W.data[k, 3] = 0.0
after = np.asarray(net.forward_arrays(X)["logits"]).argmax(1)

expected = fires & (before == 3)
must_not = ~expected
changed = before != after

print("  weight after  : %+.6f" % net.answer.W.data[k, 3])
print()
print("windows where the model answered 3 with the concept firing (expected to change): %d" % expected.sum())
print("  of those, actually changed : %d  (%.1f%%)" % ((changed & expected).sum(),
                                                        100.0 * (changed & expected).sum() / max(1, expected.sum())))
print("windows that should NOT change: %d" % must_not.sum())
print("  of those, actually changed : %d   <-- must be 0" % (changed & must_not).sum())
print()
acc_before = float((before == y).mean())
acc_after = float((after == y).mean())
print("accuracy before the cut: %.4f   after: %.4f   difference: %+.4f" % (acc_before, acc_after, acc_after - acc_before))

ok = (changed & must_not).sum() == 0 and (changed & expected).sum() > 0
print()
print("VERDICT: %s" % ("the wire behaved exactly as the reading predicts"
                      if ok else "FAILED - the edit changed behaviour outside what the reading predicted"))
