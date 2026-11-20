"""LOOK INSIDE: is a concept's INPUT detector coupled to its OUTPUT push? Read-only.

For each concept: input quality (trained-label AUROC from the honesty audit) vs output content (share of its own answer.W row landing on
its own trained word ids). Tests the mechanism claim that the name describes the detector but not the push.
"""
import sys, os, json
import numpy as np

ROOT = "/run/media/yahya/HARD DISK 4/GlassNet"
os.chdir(ROOT)
vocab = json.load(open("data/chat/prepared/vocab_v12000.json"))
if isinstance(vocab, dict):
    vocab = vocab.get("vocab") or list(vocab.keys())
vmap = {w: i for i, w in enumerate(vocab)}
# THE ROWS ARE NOT ALWAYS answer.W. In structural mode the answer matrix is built from the concept's own word embeddings plus a
# learned correction, so reading answer.W there would measure a parameter the model never uses and report a meaningless number.
# LensNet.effective_answer_rows() returns exactly the matrix the forward multiplies against, in both modes.
import argparse
_ap = argparse.ArgumentParser()
_ap.add_argument("--ckpt", default="lens/runs/chat/nodirect1024_wide60_lam1.0_data4m_e12_s0_best.npz")
_a, _ = _ap.parse_known_args()
os.chdir("/run/media/yahya/HARD DISK 4/GlassNet")
sys.path.insert(0, "/run/media/yahya/HARD DISK 4/GlassNet")
import lens
_net = lens.load(_a.ckpt, device="cpu")
if hasattr(_net, "effective_answer_rows"):
    W = np.abs(np.asarray(_net.effective_answer_rows(), dtype=np.float64))
    _mode = "structural" if getattr(_net, "structural_answer", False) else "free answer.W"
else:
    _c = np.load(_a.ckpt, allow_pickle=True)
    W = np.abs(_c["answer.W"].astype(np.float64))
    _mode = "free answer.W (no effective_answer_rows)"
print("rows read from: %s" % _mode)
spec = json.load(open("lens/runs/chat/concept_spec_wide60.json"))
names = [x["name"] for x in spec["kept"]]
words = {x["name"]: set(x["words"]) for x in spec["kept"]}
print("vocab %d | concepts %d | answer.W %s" % (len(vocab), len(names), W.shape))

own_mass = {}
for i, nm in enumerate(names[:W.shape[0]]):
    ids = [vmap[w] for w in words.get(nm, set()) if w in vmap]
    tot = W[i].sum()
    own_mass[nm] = float(W[i][ids].sum() / tot) if (ids and tot > 0) else 0.0

# input quality from the audit file (per-concept trained-label AUROC), all three seeds averaged where present
inp = {}
for s in (0, 1, 2):
    p = "lens/runs/SHIPPED-HONESTY-s%d.txt" % s
    if not os.path.exists(p):
        continue
    for line in open(p):
        parts = line.split()
        if len(parts) >= 3 and parts[0] in own_mass:
            try:
                inp.setdefault(parts[0], []).append(float(parts[1]))
            except ValueError:
                pass
inp = {k: float(np.mean(v)) for k, v in inp.items()}
print("concepts with an input-side number: %d" % len(inp))

vals = np.array([own_mass[n] for n in names[:W.shape[0]]])
print("\nM1: median output own-word mass across %d concepts = %.4f" % (len(vals), float(np.median(vals))))
print("M2: concepts at or above 0.05 output own-word mass: %d of %d" % (int((vals >= 0.05).sum()), len(vals)))
top = sorted(own_mass.items(), key=lambda x: -x[1])[:6]
print("    highest: %s" % ", ".join("%s %.3f" % (n, v) for n, v in top))

common = [n for n in inp if n in own_mass]
if len(common) >= 6:
    a = np.array([inp[n] for n in common]); b = np.array([own_mass[n] for n in common])
    ra = np.argsort(np.argsort(a)).astype(float); rb = np.argsort(np.argsort(b)).astype(float)
    rho = float(np.corrcoef(ra, rb)[0, 1])
    print("\nM3: rank correlation(input quality, output own-word mass) over %d concepts = %.3f" % (len(common), rho))
    print("    input  range %.3f-%.3f   output range %.4f-%.4f" % (a.min(), a.max(), b.min(), b.max()))
    for n in sorted(common, key=lambda x: -inp[x])[:6]:
        print("      %-22s input %.4f   output %.4f" % (n, inp[n], own_mass[n]))
else:
    rho = None
    print("\nM3: too few overlapping concepts to correlate")
json.dump({"median_own_mass": float(np.median(vals)), "ge_0_05": int((vals >= 0.05).sum()),
           "n": int(len(vals)), "rho": rho, "own_mass": own_mass}, open("lens/runs/INOUT.json", "w"), indent=1)
