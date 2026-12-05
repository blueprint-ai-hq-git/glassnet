"""STEP-0 EQUIVALENCE: adding a transformer block must not change a single prediction before training starts.

Why this gate exists: the project has already shipped one silent no-op (a flag that reached argparse and the model signature but not the construction site) and one
arm whose measurement came back empty while the runner said COMPLETE. A new architecture path is exactly the place where that class of failure is most likely, so
the rule is: with the block gated to zero, the new model must reproduce the shipped model's logits, and with the gate open it must NOT - otherwise the gate is
untested and proves nothing.

The equivalence is possible because the shipped model's input is the concatenation of the window's embeddings. A pre-norm block with a ZERO-INITIALISED output
projection adds exactly zero to each position, so the concatenation of residual vectors is bit-identical to the old input, and the concept and answer layers can be
transferred unchanged.

Shapes: d=1024, window 32, so the block operates per position (32 positions x 1024) and the concatenation is again 32768 features - the shipped concept.W (32768, K)
applies directly.
"""
import numpy as np

P = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CK = P + "/lens/runs/chat/nodirect1024_wide60_lam1.0_data4m_e12_s0_best.npz"
rng = np.random.default_rng(0)

d = np.load(CK, allow_pickle=True)
emb, cW, cb, aW, ab = d["emb"], d["concept.W"], d["concept.b"], d["answer.W"], d["answer.b"]
V, Dm = emb.shape
W = cW.shape[0] // Dm
K = cW.shape[1]
print("shipped checkpoint: V=%d D=%d W=%d K=%d" % (V, Dm, W, K))

# --- the shipped forward, verbatim from lens/model.py:434
def old_forward(ids):
    x = emb[ids].reshape(len(ids), W * Dm)
    h = 1.0 / (1.0 + np.exp(-(x @ cW + cb)))
    return h @ aW + ab

# --- one pre-norm block, forward only (gradients already certified in tools/gradcheck_newops.py)
H, G, Dh, FF = 16, 4, Dm // 16, 4 * Dm
scale = 0.02
Wq = (rng.standard_normal((Dm, H * Dh)) * scale).astype(np.float32)
Wk = (rng.standard_normal((Dm, G * Dh)) * scale).astype(np.float32)
Wv = (rng.standard_normal((Dm, G * Dh)) * scale).astype(np.float32)
Wo = np.zeros((H * Dh, Dm), dtype=np.float32)          # ZERO INIT: the block adds nothing at step 0
Wg = (rng.standard_normal((Dm, FF)) * scale).astype(np.float32)
Wu = (rng.standard_normal((Dm, FF)) * scale).astype(np.float32)
Wd = np.zeros((FF, Dm), dtype=np.float32)              # ZERO INIT
n1 = np.ones(Dm, dtype=np.float32)
n2 = np.ones(Dm, dtype=np.float32)
alpha = 0.0                                             # the gate itself

def rmsnorm(x, g, eps=1e-6):
    r = np.sqrt((x * x).mean(axis=-1, keepdims=True) + eps)
    return g * x / r

def rope(x, pos, theta=1e6):
    T, Hh, Dh_ = x.shape
    half = Dh_ // 2
    inv = theta ** (-np.arange(half) / half)
    ang = pos[:, None] * inv[None, :]
    c, s = np.cos(ang)[:, None, :], np.sin(ang)[:, None, :]
    x1, x2 = x[..., :half], x[..., half:]
    return np.concatenate([x1 * c - x2 * s, x1 * s + x2 * c], axis=-1)

def silu(x):
    return x / (1.0 + np.exp(-x))

def block_forward(x, pos):
    """x: (T, D) -> (T, D). Pre-norm attention then pre-norm SwiGLU, both residual."""
    T = x.shape[0]
    xn = rmsnorm(x, n1)
    q = rope((xn @ Wq).reshape(T, H, Dh), pos).reshape(T, H * Dh)
    k = rope((xn @ Wk).reshape(T, G, Dh), pos).reshape(T, G * Dh)
    v = (xn @ Wv).reshape(T, G, Dh)
    k2 = np.repeat(k.reshape(T, G, Dh), H // G, axis=1)
    v2 = np.repeat(v, H // G, axis=1)
    sc = np.einsum("thd,shd->hts", q.reshape(T, H, Dh), k2) / np.sqrt(Dh)
    sc = np.where(np.triu(np.ones((T, T), dtype=bool), k=1)[None], -1e30, sc)
    sc = sc - sc.max(axis=-1, keepdims=True)
    p = np.exp(sc); p = p / p.sum(axis=-1, keepdims=True)
    o = np.einsum("hts,shd->thd", p, v2).reshape(T, H * Dh)
    x = x + (o @ Wo) * alpha
    xn2 = rmsnorm(x, n2)
    mlp = (silu(xn2 @ Wg) * (xn2 @ Wu)) @ Wd
    x = x + mlp * alpha
    return x

def new_forward(ids):
    out = []
    for row in ids:
        T = len(row)
        x = emb[row].astype(np.float32)
        x = block_forward(x, np.arange(T, dtype=np.float32))
        out.append(x.reshape(T * Dm))
    x = np.stack(out)
    h = 1.0 / (1.0 + np.exp(-(x @ cW + cb)))
    return h @ aW + ab

ids = rng.integers(0, V, size=(16, W))
a = old_forward(ids)
b = new_forward(ids)
diff = float(np.max(np.abs(a - b)))
print()
print("GATE CLOSED (alpha=0, zero-init output projections):")
print("  max |old - new| logits = %.3e  -> %s" % (diff, "IDENTICAL" if diff < 1e-4 else "DIFFERENT"))

# THE FIRST VERSION OF THIS TEST WAS VACUOUS and it was caught here: it opened alpha while Wo and Wd were still zero matrices, so the block contributed
# nothing either way and both runs reported the same difference. A gate test that cannot distinguish open from closed proves nothing. The correct simulation of
# "after one training step" is alpha=1 AND nonzero output projections.
Wo[:] = (rng.standard_normal(Wo.shape) * 0.02).astype(np.float32)
Wd[:] = (rng.standard_normal(Wd.shape) * 0.02).astype(np.float32)
alpha = 1.0
b2 = new_forward(ids)
diff2 = float(np.max(np.abs(a - b2)))
print("GATE OPEN (alpha=1, random block weights):")
print("  max |old - new| logits = %.3e  -> %s" % (diff2, "the block changes the prediction, so the gate is real" if diff2 > 1e-3 else "NO EFFECT - gate is a no-op"))

ok = (diff < 1e-4) and (diff2 > 1e-3)
print()
print("VERDICT: %s" % ("STEP-0 EQUIVALENCE PROVED and the gate is not vacuous" if ok else "PROBLEM - see the two lines above"))
