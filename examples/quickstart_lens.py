# QUICKSTART: the readable library, end to end, in about 20 lines and about one second.
#
# Read this first: every other example in this folder drives the older `glassnet` engine, and one of
# them trains a full Fashion-MNIST model - I ran it and it did not finish in five minutes, so it is not a
# quickstart. This one uses the library the project is actually about (`lens`), imports from an installed
# copy rather than the source tree, and prints a real accuracy, a real explanation and a real audit.
#
# It also demonstrates the thing this project exists for. Run it with lam_concept=0.1 (the library
# default) and the task accuracy is 1.0000 while the concept named `contains_7` scores AUROC 0.004 -
# the neuron fires exactly when token 7 is ABSENT. The model is right for the wrong reason, and only the
# audit says so. At lam_concept=1.0 the same task gives 1.0000 accuracy with AUROC 1.0, 1.0, 0.98.
#
#   pip install glassnet         # or put the installed directory on PYTHONPATH
#   python examples/quickstart_lens.py
import numpy as np
import lens

rng = np.random.default_rng(0)
# A next-token task with a rule a person can check by eye:
# if token 7 appears in the window, the next token is 3; otherwise it is 9.
X = rng.integers(0, 12, size=(4000, 8))
y = np.where((X == 7).any(axis=1), 3, 9)

concepts = lens.concepts_from_words(X, [7, 3, 9])            # named, measurable concepts
net = lens.Net(vocab=12, concepts=concepts, d=32, window=8, lam_concept=1.0)   # 1. build
result = lens.train(net, X, y, epochs=10)                     # 2. train

logits = np.asarray(net.forward_arrays(X)["logits"])
accuracy = float((logits.argmax(1) == y).mean())

print("model      :", result)
print("task       : next token is 3 when 7 is in the window, else 9")
print("accuracy   : %.4f on the training corpus" % accuracy)
print("\n3. explain() - the exact arithmetic behind one answer:")
print(lens.explain(net, X[0]))
print("\n4. audit() - does each concept mean what its name says:")
print(lens.audit(net, X))
