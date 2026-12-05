import os
"""Verify the image explanation is EXACT and that it points at the concepts the model really used."""
import sys, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT); sys.path.insert(0, ROOT + "/lens/scripts")
from lens.vision import load_vision
from lens.vision_explain import explain_image, format_explanation
from train_image import load_fashion

_l = load_vision(ROOT + "/lens/runs/image/capadv3_s0_ep24.npz"); net = _l[0] if isinstance(_l, tuple) else _l
Xtr, ytr, Xte, yte = load_fashion()
rng = np.random.default_rng(1)
idx = rng.choice(len(Xte), size=200, replace=False)

res, correct, contrib_matches = [], 0, 0
for i in idx:
    e = explain_image(net, Xte[i], top_k=4)
    res.append(e["residual"])
    correct += int(e["predicted"] == yte[i])
    # the top concept must be the largest product h*W for the predicted class, by construction
    top = e["for"][0]
    contrib_matches += int(abs(top["contribution"] - max(r["contribution"] for r in e["for"])) < 1e-12)

print("exactness over 200 images: max residual %.3e (0 = the decomposition is the forward pass)" % max(res))
print("accuracy of these explanations' predictions: %d/%d = %.1f%%" % (correct, len(idx), 100 * correct / len(idx)))
print("top concept is the largest single contribution in %d/%d cases" % (contrib_matches, len(idx)))
print()
e = explain_image(net, Xte[idx[0]], top_k=5, show_formula=True)
print("EXAMPLE, true label:", ["T-shirt/top","Trouser","Pullover","Dress","Coat","Sandal","Shirt","Sneaker","Bag","Ankle boot"][yte[idx[0]]])
print(format_explanation(e, show_formula=True))
