"""Why does generation loop when next-token accuracy is 16.7%? Measure exposure bias, do not theorise.

Held-out next-token accuracy is 16.70% with a broad, mildly under-confident distribution. Greedy generation walks into "the and of the" loops. The obvious candidate is
EXPOSURE BIAS: during training the model is always fed real corpus tokens, but at generation it is fed its own predictions, and one wrong token moves the state somewhere it
has never been.

Two runs from the SAME starting context, same model, same 40 steps:
  teacher-forced  - feed the true next token each step, score the prediction (the training condition)
  free-running    - feed the model's own argmax each step, score against the true token (the generation condition)

If free-running accuracy collapses and its outputs repeat, exposure bias is the mechanism. If free-running accuracy holds near 16.7%, it is not, and the loop is something else.
"""
import json, numpy as np
P = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
W = P + "/data/chat/prepared_mix_ctrl_honest"
words = json.load(open(W + "/vocab_v12000.json")); UNK = words.index("<unk>")
import sys as _s
CK = _s.argv[1] if len(_s.argv) > 1 else P + "/lens/runs/chat/scan9_ep1500.npz"
p_ck = CK
z = np.load(CK, allow_pickle=False)
print("scoring checkpoint:", CK.split("/")[-1])
p = {k: z[k].astype(np.float64) for k in z.files if k != "__meta__"}
ids = np.load(W + "/ids_v12000.npy", mmap_mode="r")
H = p["Wh"].shape[0]
CTX, STEP = 64, 40

def step_state(h, i):
    return np.tanh(p["emb"][i] @ p["Wx"] + h @ p["Wh"] + p["b"])

def logits_from(h):
    s = np.sqrt(np.mean(h ** 2) + 1e-8)
    lg = ((h / s) * p["gain_ro"]) @ p["Wa"] + p["ba"]
    lg = lg + np.maximum(p["emb"][np.argmax(np.abs(h))] * 0, 0.0)   # direct term is token-conditioned; handled by caller
    return lg

def full(h, last_tok):
    s = np.sqrt(np.mean(h ** 2) + 1e-8)
    lg = ((h / s) * p["gain_ro"]) @ p["Wa"] + p["ba"]
    if "Wd" in p:
        lg = lg + np.maximum(p["emb"][last_tok] @ p["Wd"], 0.0) @ p["emb"].T
    lg = lg.copy(); lg[UNK] = -1e9
    return lg

NSTARTS = 8
tf_ok = fr_ok = tot = 0
rep_ratios = []
for k in range(NSTARTS):
    start = int(len(ids) * 0.97) + k * 200
    ctx = np.asarray(ids[start:start + CTX], dtype=np.int64)
    truth = np.asarray(ids[start + CTX:start + CTX + STEP], dtype=np.int64)
    h0 = np.zeros(H)
    for i in ctx: h0 = step_state(h0, i)
    # teacher forced
    h = h0.copy()
    for t in range(STEP):
        pred = int(full(h, int(ctx[-1] if t == 0 else truth[t - 1])).argmax())
        tf_ok += int(pred == truth[t]); tot += 1
        h = step_state(h, int(truth[t]))
    # free running
    h = h0.copy(); last = int(ctx[-1]); outs = []
    for t in range(STEP):
        pred = int(full(h, last).argmax())
        fr_ok += int(pred == truth[t])
        outs.append(pred); last = pred
        h = step_state(h, pred)
    uniq = len(set(outs))
    rep_ratios.append(1.0 - uniq / STEP)
print("teacher-forced accuracy : %.2f%%  (%d tokens)" % (100 * tf_ok / tot, tot))
print("free-running accuracy   : %.2f%%  (%d tokens)" % (100 * fr_ok / tot, tot))
print("free-running repetition : %.2f mean (1 - unique/40); 1.0 = same token every step" % float(np.mean(rep_ratios)))
print()
print("VERDICT: %s" % ("EXPOSURE BIAS confirmed - accuracy collapses when the model eats its own output, and repetition rises with it"
                       if fr_ok < 0.5 * tf_ok and np.mean(rep_ratios) > 0.3 else
                       "exposure bias does NOT explain it - free-running accuracy is not collapsing, so the loop has another cause"))
