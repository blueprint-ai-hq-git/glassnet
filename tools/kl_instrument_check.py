ROOT = os.path.dirname(os.path.abspath(__file__))  # resolved from this file; no machine path
import os
"""Is the KL instrument able to move at all?

Every "input-flat" conclusion in this project rests on one number: the KL between next-token distributions for
different prompts. If that number is broken, the conclusions are worthless. So this tests the instrument
against reads it must respond to - it deliberately damages the model in known ways and reports what KL does.

A metric that stays near 0.015 while the readout is replaced by noise is blind, and every earlier verdict
would have to be re-read. A metric that rises with the damage is trustworthy.
"""
import json, re, sys
import numpy as np

W = "ROOT/data/chat/prepared_mix_ctrl_honest"
words = json.load(open(W + "/vocab_v12000.json"))
UNK = words.index("<unk>"); stoi = {w: i for i, w in enumerate(words)}


def load(path):
    z = np.load(path, allow_pickle=False)
    return {k: z[k].astype(np.float64) for k in z.files if k != "__meta__"}


def enc(t):
    return [stoi.get(x, UNK) for x in re.findall(r"[A-Za-z']+|[0-9]+|[^\sA-Za-z0-9]", t.lower())]


def state(p, q):
    h = np.zeros(p["Wh"].shape[0])
    for i in enc(q):
        h = np.tanh(p["emb"][i] @ p["Wx"] + h @ p["Wh"] + p["b"])
    return h


def prob(p, q, readout=None):
    h = state(p, q)
    Wa, ba = (readout if readout else (p["Wa"], p["ba"]))
    lg = h @ Wa + ba
    if "Wd" in p:
        lg = lg + np.maximum(p["emb"][enc(q)[-1]] @ p["Wd"], 0.0) @ p["emb"].T
    lg[UNK] = -1e9
    z = np.exp(lg - lg.max())
    return z / z.sum()


QS = ["hello", "quantum", "sad", "france", "computer", "sea"]


def kl_across(p, readout=None):
    Pr = [prob(p, q, readout) for q in QS]
    return max(abs(float(np.sum(Pr[a] * np.log((Pr[a] + 1e-12) / (Pr[b] + 1e-12)))))
               for a in range(6) for b in range(a + 1, 6))


ck = sys.argv[1] if len(sys.argv) > 1 else "ROOT/lens/runs/chat/scan8_ep750.npz"
p = load(ck)
base = kl_across(p)
print("%s" % ck.split("/")[-1])
print("baseline KL (six words, model as trained)      : %.4f nats" % base)

# damage 1: replace the readout with random noise at rising strength
rng = np.random.default_rng(0)
sd = float(np.std(p["Wa"]))
for scale in (0.1, 0.5, 1.0, 4.0):
    Wa = rng.normal(0.0, sd * scale, size=p["Wa"].shape)
    ba = np.zeros_like(p["ba"])
    print("readout replaced by noise, sd x%-4.1f         : KL %.4f" % (scale, kl_across(p, (Wa, ba))))

# damage 2: scale the real readout up and down (a change the model itself could make)
for scale in (0.25, 0.5, 2.0, 8.0):
    print("real readout scaled x%-4.2f                    : KL %.4f" % (scale, kl_across(p, (p["Wa"] * scale, p["ba"] * scale))))

# damage 3: use a DIFFERENT checkpoint's readout (similar but not identical model)
try:
    other = load("ROOT/lens/runs/chat/scan8_ep500.npz")
    if other["Wa"].shape == p["Wa"].shape:
        print("readout borrowed from scan8_ep500            : KL %.4f" % kl_across(p, (other["Wa"], other["ba"])))
except OSError:
    pass

# control: the same readout twice must give exactly the baseline (the metric has no noise floor)
print("control, readout unchanged                    : KL %.4f  (must equal baseline exactly)" % kl_across(p, (p["Wa"], p["ba"])))
