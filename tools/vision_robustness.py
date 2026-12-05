"""Is 84% a fair-weather number? Measure how the readable vision model degrades under ordinary input shifts.

Every accuracy figure this project has published for the image model was measured on the clean test set. A number that only holds on pristine inputs is not a shippable number, so
this applies the shifts a real user produces - brightness, contrast, blur, noise, small translations - and reports the accuracy each one costs.

The concepts themselves are brightness/contrast/edge formulas, so they are EXPECTED to be sensitive to exactly these shifts. If accuracy collapses under a mild brightness change,
then the readable design has a specific, nameable weakness rather than a vague one.
"""
import sys, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT); sys.path.insert(0, ROOT + "/lens/scripts")
from lens.vision import load_vision
from train_image import load_fashion

CK = sys.argv[1] if len(sys.argv) > 1 else ROOT + "/lens/runs/image/capadv3_s0_ep24.npz"
_l = load_vision(CK); net = _l[0] if isinstance(_l, tuple) else _l
Xtr, ytr, Xte, yte = load_fashion()
rng = np.random.default_rng(0)
idx = rng.choice(len(Xte), size=3000, replace=False)
X, y = Xte[idx], yte[idx]

def acc(Z):
    return 100.0 * float((net.forward_arrays(Z.astype(np.float32))["logits"].argmax(1) == y).mean())

def shift(Z, dx, dy):
    I = Z.reshape(-1, 28, 28)
    out = np.zeros_like(I)
    ys = slice(max(0, dy), 28 + min(0, dy)); xs = slice(max(0, dx), 28 + min(0, dx))
    ys2 = slice(max(0, -dy), 28 + min(0, -dy)); xs2 = slice(max(0, -dx), 28 + min(0, -dx))
    out[:, ys2, xs2] = I[:, ys, xs]
    return out.reshape(len(Z), -1)

def blur(Z):
    I = Z.reshape(-1, 28, 28)
    K = np.array([1, 2, 1], dtype=np.float32) / 4.0
    A = np.apply_along_axis(lambda r: np.convolve(r, K, mode="same"), 2, I)
    A = np.apply_along_axis(lambda r: np.convolve(r, K, mode="same"), 1, A)
    return np.clip(A, 0, 1).reshape(len(Z), -1)

base = acc(X)
cases = [
    ("clean", X),
    ("brightness +0.10", np.clip(X + 0.10, 0, 1)),
    ("brightness +0.20", np.clip(X + 0.20, 0, 1)),
    ("brightness -0.10", np.clip(X - 0.10, 0, 1)),
    ("brightness -0.20", np.clip(X - 0.20, 0, 1)),
    ("contrast x1.30 (about mean)", np.clip((X - 0.5) * 1.3 + 0.5, 0, 1)),
    ("contrast x0.70 (about mean)", np.clip((X - 0.5) * 0.7 + 0.5, 0, 1)),
    ("gaussian noise sd 0.05", np.clip(X + rng.standard_normal(X.shape).astype(np.float32) * 0.05, 0, 1)),
    ("gaussian noise sd 0.10", np.clip(X + rng.standard_normal(X.shape).astype(np.float32) * 0.10, 0, 1)),
    ("blur 3-tap binomial", blur(X)),
    ("shift 1 px right", shift(X, 1, 0)),
    ("shift 1 px down", shift(X, 0, 1)),
    ("shift 2 px right", shift(X, 2, 0)),
]
print("checkpoint %s | %d held-out images" % (CK.split("/")[-1], len(y)))
print()
print("%-30s %9s %9s" % ("input", "accuracy", "cost"))
for name, Z in cases:
    a = acc(Z)
    print("%-30s %8.2f%% %+8.2f" % (name, a, a - base))
print()
print("the CLEAN figure is the one every earlier table quoted; the rest is what a user produces.")
