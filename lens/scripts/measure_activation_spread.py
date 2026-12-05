
import sys, os, json, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "lens", "scripts")); os.chdir(ROOT)
os.environ.setdefault("CHAT_DATA_DIR", os.path.join(ROOT, "data", "chat", "prepared_mix_ctrl_honest"))
import chat_data
d = chat_data.build(); ids, bounds, split = d["ids"], d["bounds"], d["split"]
starts = []
for j in range(len(bounds)-1):
    if split[j] == 1 and (bounds[j+1]-bounds[j]) > 32:
        starts.extend(range(bounds[j], bounds[j+1]-32))
        if len(starts) > 4000: break
Xw = np.stack([ids[p:p+32] for p in np.array(starts[:4000])])
out = {}
for tag in sys.argv[1:]:
    ck = "lens/runs/chat/%s_best.npz" % tag
    if not os.path.exists(ck):
        print("%-26s MISSING" % tag); continue
    c = np.load(ck, allow_pickle=True)
    a = c["emb"].astype(np.float64)[Xw].reshape(len(Xw), -1) @ c["concept.W"].astype(np.float64) + c["concept.b"].astype(np.float64)
    ev = np.clip(np.linalg.eigvalsh(np.cov(a, rowvar=False))[::-1], 0, None)
    pr = float((ev.sum()**2) / (ev**2).sum())
    lg = a @ c["answer.W"].astype(np.float64) + c["answer.b"].astype(np.float64)
    toks = len(np.unique(lg.argmax(1)))
    K = a.shape[1]
    print("%-26s K=%-3d effective dims %5.2f of %d (%.0f%%)  top5 var %.2f  distinct tokens %d" % (
        tag, K, pr, K, 100*pr/K, float((ev[:5]/ev.sum()).sum()), toks))
    out[tag] = {"K": K, "eff_dims": pr, "distinct": toks}
json.dump(out, open("lens/runs/ACTIVATION-COLLAPSE.json", "w"), indent=1)
