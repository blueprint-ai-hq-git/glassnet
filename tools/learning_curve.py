"""Held-out accuracy as a function of training steps, from the checkpoints already on disk.

The matched 3k comparison established that doubling training moved held-out from 16.27% to 21.03% at radius 0.9. The open question for the 6000-step arm is whether that curve is still
rising or has flattened. This measures the curve directly on every 250-step checkpoint of the radius-0.9 arm, so the answer is a shape rather than a hope.

Same protocol as tools/eval_radius_arm.py: 12 held-out chunks, scored positions 64..127, target = next token, fixed seed.
"""
import sys, json, glob, numpy as np
P = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
W = P + "/data/chat/prepared_mix_ctrl_honest"
words = json.load(open(W + "/vocab_v12000.json")); UNK = words.index("<unk>")
ids = np.load(W + "/ids_v12000.npy", mmap_mode="r")
CHUNK, SCORE_N = 128, 64
train_hi = len(ids) - 500_000

def heldout(p, n=12):
    rr = np.random.default_rng(999); ok = 0; tot = 0; tl = 0.0
    for _ in range(n):
        i = int(rr.integers(train_hi, len(ids) - CHUNK - 2))
        tok = np.asarray(ids[i:i + CHUNK], dtype=np.int64)
        h = np.zeros(p["Wh"].shape[0])
        for t in range(CHUNK - 1):
            h = np.tanh(p["emb"][tok[t]] @ p["Wx"] + h @ p["Wh"] + p["b"])
            if t >= CHUNK - SCORE_N:
                s = np.sqrt(np.mean(h ** 2) + 1e-8)
                lg = ((h / s) * p["gain_ro"]) @ p["Wa"] + p["ba"]
                if "Wd" in p:
                    lg = lg + np.maximum(p["emb"][tok[t]] @ p["Wd"], 0.0) @ p["emb"].T
                lg = lg.copy(); lg[UNK] = -1e9
                y = int(tok[t + 1]); m = lg.max(); pr = np.exp(lg - m); pr /= pr.sum()
                tl += -np.log(pr[y] + 1e-12)
                ok += int(int(lg.argmax()) == y); tot += 1
    return 100.0 * ok / tot, tl / tot

prefix = sys.argv[1] if len(sys.argv) > 1 else P + "/lens/runs/chat/scan11_r090_ep"
files = sorted(glob.glob(prefix + "*.npz"), key=lambda f: int(f.rsplit("ep", 1)[1].split(".")[0]))
print("%-28s %8s %10s %10s" % ("checkpoint", "step", "held-out", "loss"))
prev = None
for f in files:
    z = np.load(f, allow_pickle=False)
    step = int(json.loads(str(z["__meta__"])).get("step", 0)) if "__meta__" in z.files else 0
    p = {k: z[k].astype(np.float64) for k in z.files if k != "__meta__"}
    acc, loss = heldout(p)
    d = "" if prev is None else "  %+.2f" % (acc - prev)
    print("%-28s %8d %9.2f%% %10.4f%s" % (f.split("/")[-1], step, acc, loss, d))
    prev = acc
