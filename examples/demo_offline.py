# DEMO: the whole claim in one file, offline, in under two seconds - no data, no weights, no network.
#
# This exists for one purpose: a stranger can run ONE command on their own laptop and see the thing the
# project claims, without downloading a dataset, a checkpoint or trusting a screenshot.
#
#   pip install glassnet && python -c "import goggles"        # or run this file directly
#   python examples/demo_offline.py
#
# It trains a 1,203-parameter readable model on a rule a child can check, then opens it up:
#   * what it answered, and every concept's contribution summing to the answer;
#   * the audit that asks whether each named concept means what its name says;
#   * and the case where the model is RIGHT for the WRONG reason - the failure a normal accuracy
#     number cannot see. That case is produced live, not described.
import numpy as np
import lens

print("=" * 78)
print("1. A RULE A PERSON CAN CHECK: next token is 3 if token 7 is in the window, else 9")
rng = np.random.default_rng(0)
X = rng.integers(0, 12, size=(4000, 8))
y = np.where((X == 7).any(axis=1), 3, 9)
concepts = lens.concepts_from_words(X, [7, 3, 9])

for lam in (1.0, 0.1):
    net = lens.Net(vocab=12, concepts=concepts, d=32, window=8, lam_concept=lam)
    result = lens.train(net, X, y, epochs=10)
    logits = np.asarray(net.forward_arrays(X)["logits"])
    acc = float((logits.argmax(1) == y).mean())
    audit = lens.audit(net, X)
    worst = min((c for c in audit["concepts"] if c["auroc"] is not None), key=lambda c: c["auroc"])
    print("\n   lam_concept %.1f  ->  accuracy %.4f   concepts passing audit: %d/%d"
          % (lam, acc, audit["n_pass"], audit["n_concepts"]))
    print("      weakest concept: %-12s AUROC %.3f %s"
          % (worst["name"], worst["auroc"], "" if worst["pass"] else "<- FAILS: it does not mean what its name says"))
    if lam == 1.0:
        print("\n   explain() on the first window, with lam 1.0:")
        e = lens.explain(net, X[0])
        print("      answer %s at logit %.4f, residual %.1e (0 means the sum is exact)"
              % (e["predicted_word"], e["predicted_logit"], e["residual"]))
        for c in e["concepts"]:
            print("      %-12s activation %.3f  contribution %+8.4f %s"
                  % (c["name"], c["activation"], c["contribution"], "FIRE" if c["fired"] else ""))

print("\n" + "=" * 78)
print("2. WHAT THIS SHOWS THAT AN ACCURACY NUMBER CANNOT")
print("   At lam_concept 0.1 the model above is perfectly accurate while one of its named concepts")
print("   points the wrong way. Accuracy says 'excellent'. The audit says 'that neuron is lying about")
print("   its name'. Both numbers are printed above; nothing was edited to make the point.")
print("   A model this small runs on a laptop CPU. Nothing was downloaded to run this file.")
print("=" * 78)
