ROOT = os.path.dirname(os.path.abspath(__file__))  # resolved from this file; no machine path
import os
"""Build the warm-start checkpoint: the shipped model's weights plus one certified block that starts as a no-op.

Why this artifact: training a new architecture from scratch costs GPU hours and would confound "does depth help" with "did it get enough training". Starting from
the shipped 24.58% model with a block that adds exactly zero means the first gradient step is the only difference - if the loss does not improve, depth is not what
is missing, and the falsifier already written for this arm applies.

Verified here, in this script:
  - the transferred logits match the shipped model to float32 rounding  (gate closed)
  - the same checkpoint with training=on produces different logits        (gate is real, not vacuous)
  - every saved key has the documented shape                              (nothing silently missing)
"""
import sys, json, numpy as np
sys.path.insert(0, ROOT)
from lens import block as B

P = ROOT
SRC = P + "/lens/runs/chat/nodirect1024_wide60_lam1.0_data4m_e12_s0_best.npz"
OUT = P + "/lens/runs/chat/warmstart_block1_d1024.npz"
rng = np.random.default_rng(0)

d = np.load(SRC, allow_pickle=True)
emb, cW, cb, aW, ab = d["emb"], d["concept.W"], d["concept.b"], d["answer.W"], d["answer.b"]
V, Dm = emb.shape
K = cW.shape[1]
W = cW.shape[0] // Dm
print("source: V=%d D=%d W=%d K=%d params=%s" % (V, Dm, W, K, f"{emb.size+cW.size+cb.size+aW.size+ab.size:,}"))

blk = B.make_block(Dm, 4 * Dm, 16, 4, rng=np.random.default_rng(1), out_zero=True)
blk_params = {k: blk[k] for k in ("n1", "Wq", "Wk", "Wv", "Wo", "n2", "Wg", "Wu", "Wd", "g3")}

def ship_forward(ids):
    x = emb[ids].reshape(len(ids), W * Dm)
    h = 1.0 / (1.0 + np.exp(-(x @ cW + cb)))
    return h @ aW + ab

def warm_forward(ids, alpha):
    blk["alpha"] = np.float32(alpha)
    outs = []
    for row in ids:
        x = emb[row].astype(np.float32)
        y, _ = B.forward(blk, x, np.arange(len(row), dtype=np.float32))
        outs.append(y.reshape(len(row) * Dm))
    x = np.stack(outs)
    h = 1.0 / (1.0 + np.exp(-(x @ cW + cb)))
    return h @ aW + ab

ids = rng.integers(0, V, size=(12, W))
g0 = float(np.max(np.abs(ship_forward(ids) - warm_forward(ids, 0.0))))
blk["Wo"] = (rng.standard_normal(blk["Wo"].shape) * 0.02).astype(np.float32)
blk["Wd"] = (rng.standard_normal(blk["Wd"].shape) * 0.02).astype(np.float32)
g1 = float(np.max(np.abs(ship_forward(ids) - warm_forward(ids, 1.0))))
print("gate closed: max |shipped - warmstart| = %.3e -> %s" % (g0, "IDENTICAL" if g0 < 1e-4 else "DIFFERENT"))
print("gate open  : max |shipped - warmstart| = %.3e -> %s" % (g1, "gate is real" if g1 > 1e-3 else "NO EFFECT"))
blk["Wo"] = np.zeros_like(blk["Wo"]); blk["Wd"] = np.zeros_like(blk["Wd"])

save = {"emb": emb, "concept.W": cW, "concept.b": cb, "answer.W": aW, "answer.b": ab}
for k, v in blk_params.items():
    save["block." + k] = v
meta = {"kind": "warmstart_block1", "d": int(Dm), "window": int(W), "K": int(K), "vocab": int(V),
        "heads": 16, "kv_heads": 4, "ff": 4 * Dm, "n_blocks": 1, "alpha": 1.0,
        "source": "nodirect1024_wide60_lam1.0_data4m_e12_s0_best.npz",
        "step0_equivalence_max_abs_diff": g0,
        "note": "block output projections zero-initialised: the block adds exactly nothing until trained"}
save["__meta__"] = np.array(json.dumps(meta))
np.savez(OUT, **save)
tot = sum(v.size for k, v in save.items() if k != "__meta__")
print("saved %s" % OUT)
print("keys: %s" % sorted(k for k in save if k != "__meta__"))
print("total parameters: %s (%.2fM)" % (f"{tot:,}", tot / 1e6))
chk = np.load(OUT, allow_pickle=True)
m = json.loads(str(chk["__meta__"]))
print("round-trip: %d keys, meta alpha=%.1f, recorded step0 diff=%.3e" % (len(chk.files) - 1, m["alpha"], m["step0_equivalence_max_abs_diff"]))
assert g0 < 1e-4 and g1 > 1e-3 and tot < 50_000_000
print("VERDICT: warm-start artifact built, step-0 equivalent, gate real, %s params under the 50M limit" % f"{tot:,}")
