"""Is own-word embedding geometry coherent, and does the correction destroy it? Read-only, no training."""
import sys, os, json
import numpy as np
ROOT = "/run/media/yahya/HARD DISK 4/GlassNet"
sys.path.insert(0, ROOT); os.chdir(ROOT)
vocab = json.load(open("data/chat/prepared/vocab_v12000.json"))
vmap = {w: i for i, w in enumerate(vocab)}
spec = json.load(open("lens/runs/chat/concept_spec_wide60.json"))

CKS = [
    ("shipped 4M (free answer.W)", "lens/runs/chat/nodirect1024_wide60_lam1.0_data4m_e12_s0_best.npz"),
    ("structural, correction carried", "lens/runs/chat/nodirect1024_structural_ac_data4m_e12_s0_best.npz"),
    ("pure structural, no correction", "lens/runs/chat/nodirect1024_purestructural_data4m_e12_s0_best.npz"),
]
print("%-32s %-12s %-12s %-10s" % ("checkpoint", "alignment", "coherence", "concepts"))
for name, path in CKS:
    if not os.path.exists(path):
        print("%-32s MISSING" % name); continue
    z = np.load(path, allow_pickle=True)
    E = np.asarray(z["emb"], dtype=np.float64)
    E = E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-12)   # unit vectors so a cosine is a dot product
    al, co = [], []
    for c in spec["kept"]:
        ids = [vmap[w] for w in c["words"] if w in vmap]
        if len(ids) < 2:
            continue
        V_ = E[ids]
        prot = V_.mean(axis=0); prot /= max(np.linalg.norm(prot), 1e-12)
        al.append(float((V_ @ prot).mean()))
        n = len(ids)
        sims = []
        for i in range(n):
            for j in range(i + 1, n):
                sims.append(float(V_[i] @ V_[j]))
        co.append(float(np.mean(sims)) if sims else 0.0)
    print("%-32s %-12.4f %-12.4f %-10d" % (name, float(np.median(al)), float(np.median(co)), len(al)))
