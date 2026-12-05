import os
"""Bit-exact identity check for lens/scan_direct_batched.train_step.

The forward and backward are fused in train_step, so an identity check has to hash the LOSS and EVERY gradient, with lr=0 so nothing is modified. Run before and after any edit to the
scan; if the hash moves, the edit changed behaviour.

  python3 tools/scan_identity_check.py            -> no memory parameters
  python3 tools/scan_identity_check.py --mem-zero -> memory parameters supplied with mem_Wo = 0

The --mem-zero hash MUST equal the plain hash: that is the strict form of "the new component is a no-op", measured inside the real trainer rather than in a toy function.
"""
import sys, hashlib, numpy as np
P_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for d in (P_DIR, P_DIR + "/lens", P_DIR + "/lens/scripts"):
    sys.path.insert(0, d)
from scan_direct_batched import train_step

CK = P_DIR + "/lens/runs/chat/scan11_r090_ep3000.npz"
z = np.load(CK, allow_pickle=False)
p = {k: z[k].astype(np.float64) for k in z.files if k != "__meta__"}
meta = __import__("json").loads(str(z["__meta__"]))
UNK = int(meta.get("unk", 0))
rng = np.random.default_rng(4242)
B, L = 4, 17
V = p["emb"].shape[0]
chunks = rng.integers(0, V, size=(B, L)).astype(np.int64)
tgt_pos = list(range(L - 1))

if "--mem-zero" in sys.argv:
    H = p["Wh"].shape[0]; K = 8
    p["mem_Wq"] = rng.standard_normal((H, H)) / np.sqrt(H)
    p["mem_Wk"] = rng.standard_normal((H, H)) / np.sqrt(H)
    p["mem_Wo"] = np.zeros((H, H))            # ZERO -> must be no-op
    p["mem_decay"] = np.full(K, 0.9)   # K is read from this length; never pass mem_K, it would become a float "parameter"

loss, acc, norm, g = train_step(p, chunks, tgt_pos, UNK, lr=0.0)
# The hash covers the loss and ONLY the pre-existing parameters. Adding a new parameter necessarily adds its gradient to `g`, so
# hashing all of `g` would report a difference even when the forward pass is a perfect no-op. What must be identical is: the loss,
# and every gradient of every parameter that existed before. The new parameters' gradients are reported separately.
PRE = ("Wa", "Wd", "Wh", "Wx", "b", "ba", "emb", "gain_ro")
hsh = hashlib.sha256()
hsh.update(np.float64(loss).tobytes()); hsh.update(np.float64(acc).tobytes())
for k in PRE:
    if k in g:
        hsh.update(np.ascontiguousarray(g[k], dtype=np.float64).tobytes())
print("loss %.12e  acc %.6f  gnorm(all) %.12e" % (loss, acc, norm))
print("gradient keys:", " ".join(sorted(g)))
print("pre-existing gradient sha256", hsh.hexdigest())
mem = {k: float(np.abs(g[k]).max()) for k in g if k.startswith("mem_")}
if mem:
    print("new-parameter max|grad|:", " ".join("%s=%.3e" % (k, v) for k, v in sorted(mem.items())))
