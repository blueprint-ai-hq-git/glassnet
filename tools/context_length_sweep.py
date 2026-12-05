"""Does free-running accuracy depend on the context length generation starts from?

The falsifier that fired last wake redirected to generation-context construction versus the training window. The trainer scores positions inside 128-token windows; the probe
started from 64. If the model only works near its training context length, the loop is a context-length artefact and not a state-collapse defect.

Same checkpoint, same 40 generation steps, same 8 starts, only the starting context length changes. Teacher-forced accuracy is measured at each length too, so a length that
helps generation but breaks prediction is visible rather than hidden.
"""
import json, numpy as np
P = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
W = P + "/data/chat/prepared_mix_ctrl_honest"
words = json.load(open(W + "/vocab_v12000.json")); UNK = words.index("<unk>")
z = np.load(P + "/lens/runs/chat/scan9_ep1500.npz", allow_pickle=False)
p = {k: z[k].astype(np.float64) for k in z.files if k != "__meta__"}
ids = np.load(W + "/ids_v12000.npy", mmap_mode="r")
H = p["Wh"].shape[0]; STEP = 40; NSTARTS = 8

def stp(h, i): return np.tanh(p["emb"][i] @ p["Wx"] + h @ p["Wh"] + p["b"])
def full(h, last):
    s = np.sqrt(np.mean(h ** 2) + 1e-8)
    lg = ((h / s) * p["gain_ro"]) @ p["Wa"] + p["ba"]
    if "Wd" in p: lg = lg + np.maximum(p["emb"][last] @ p["Wd"], 0.0) @ p["emb"].T
    lg = lg.copy(); lg[UNK] = -1e9
    return lg

print("%5s %14s %14s %12s" % ("ctx", "teacher-forced", "free-running", "repetition"))
base = int(len(ids) * 0.97)
for CTX in (4, 16, 32, 64, 96, 128):
    tf = fr = tot = 0; reps = []
    for k in range(NSTARTS):
        s0 = base + k * 200 + (128 - CTX)
        ctx = np.asarray(ids[s0:s0 + CTX], dtype=np.int64)
        truth = np.asarray(ids[s0 + CTX:s0 + CTX + STEP], dtype=np.int64)
        h0 = np.zeros(H)
        for i in ctx: h0 = stp(h0, i)
        h = h0.copy()
        for t in range(STEP):
            last = int(ctx[-1]) if t == 0 else int(truth[t - 1])
            tf += int(int(full(h, last).argmax()) == truth[t]); tot += 1
            h = stp(h, int(truth[t]))
        h = h0.copy(); last = int(ctx[-1]); outs = []
        for t in range(STEP):
            pr = int(full(h, last).argmax())
            fr += int(pr == truth[t]); outs.append(pr)
            last = pr; h = stp(h, pr)
        reps.append(1.0 - len(set(outs)) / STEP)
    print("%5d %13.2f%% %13.2f%% %11.2f" % (CTX, 100 * tf / tot, 100 * fr / tot, float(np.mean(reps))))
