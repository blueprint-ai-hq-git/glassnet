ROOT = os.path.dirname(os.path.abspath(__file__))  # resolved from this file; no machine path
import os
"""Judge run 9 on the criteria written before it ran - and refuse to call a KL win real without the guards.

F1  KL across six prefix-free words (bar > 0.05)
F2  state cosine across those inputs (bar < 0.5)
F4  trained readout vs a random-noise readout at the same scale (must beat it 2x, i.e. KL > 0.030)
G1  gain_ro bounds: an unbounded gain means saturation, not sensitivity
G2  mean predictive entropy: collapse toward 0 alongside a KL rise means the same thing

Usage: python3 tools/eval_run9.py CHECKPOINT.npz [--json out.json]
"""
import json, re, sys
import numpy as np

W = "ROOT/data/chat/prepared_mix_ctrl_honest"
words = json.load(open(W + "/vocab_v12000.json"))
UNK = words.index("<unk>"); stoi = {w: i for i, w in enumerate(words)}
QS = ["hello", "quantum", "sad", "france", "computer", "sea"]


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


def readout_in(p, h):
    if "gain_ro" in p:
        s = np.sqrt(np.mean(h ** 2, axis=-1, keepdims=True) + 1e-8)
        return (h / s) * p["gain_ro"]
    return h


def logits(p, q, Wa=None, ba=None):
    h = readout_in(p, state(p, q))
    lg = h @ (p["Wa"] if Wa is None else Wa) + (p["ba"] if ba is None else ba)
    if "Wd" in p:
        lg = lg + np.maximum(p["emb"][enc(q)[-1]] @ p["Wd"], 0.0) @ p["emb"].T
    return lg


def softmax(x):
    x = x.copy(); x[UNK] = -1e9
    z = np.exp(x - x.max()); return z / z.sum()


def metrics(p, Wa=None, ba=None):
    Pr = [softmax(logits(p, q, Wa, ba)) for q in QS]
    kl = max(abs(float(np.sum(Pr[a] * np.log((Pr[a] + 1e-12) / (Pr[b] + 1e-12)))))
             for a in range(6) for b in range(a + 1, 6))
    H = float(np.mean([-(Pt * np.log(Pt + 1e-12)).sum() for Pt in Pr]))
    St = [state(p, q) for q in QS]
    cs = max(float(St[a] @ St[b] / (np.linalg.norm(St[a]) * np.linalg.norm(St[b]) + 1e-12))
             for a in range(6) for b in range(a + 1, 6))
    return kl, cs, H


def main():
    ck = sys.argv[1]
    p = load(ck)
    kl, cs, H = metrics(p)
    # F4 control: random readout at the trained readout's own scale, fixed seed so it is reproducible
    rng = np.random.default_rng(0)
    sd = float(np.std(p["Wa"]))
    noise_kls = []
    for i in range(3):
        Wa = rng.normal(0.0, sd, size=p["Wa"].shape)
        nk, _, _ = metrics(p, Wa, np.zeros_like(p["ba"]))
        noise_kls.append(nk)
    noise_kl = float(np.mean(noise_kls))
    out = {
        "checkpoint": ck.split("/")[-1],
        "F1_kl": kl, "F1_pass": kl > 0.05,
        "F2_state_cosine": cs, "F2_pass": cs < 0.5,
        "F4_trained_kl": kl, "F4_noise_kl": noise_kl,
        "F4_ratio": kl / max(noise_kl, 1e-12), "F4_pass": kl > 2 * noise_kl and kl > 0.030,
        "G1_gain_min": float(p["gain_ro"].min()) if "gain_ro" in p else None,
        "G1_gain_max": float(p["gain_ro"].max()) if "gain_ro" in p else None,
        "G2_entropy": H, "G2_entropy_fraction_of_uniform": H / float(np.log(len(words))),
    }
    print(json.dumps(out, indent=1))
    verdict = []
    verdict.append("F1 %s (KL %.4f, bar >0.05)" % ("PASS" if out["F1_pass"] else "FAIL", kl))
    verdict.append("F2 %s (cosine %.4f, bar <0.5)" % ("PASS" if out["F2_pass"] else "FAIL", cs))
    verdict.append("F4 %s (trained %.4f vs noise %.4f, ratio %.2fx, needs >2x and >0.030)"
                   % ("PASS" if out["F4_pass"] else "FAIL", kl, noise_kl, out["F4_ratio"]))
    if out["G1_gain_max"] is not None:
        verdict.append("G1 gain range %.3f..%.3f" % (out["G1_gain_min"], out["G1_gain_max"]))
    verdict.append("G2 entropy %.3f (%.1f%% of uniform)" % (H, 100 * out["G2_entropy_fraction_of_uniform"]))
    print("\n".join(verdict))
    if len(sys.argv) > 3 and sys.argv[2] == "--json":
        open(sys.argv[3], "w").write(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
