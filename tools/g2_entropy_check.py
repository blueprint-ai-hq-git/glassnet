"""Reconcile G2: is the model's predictive entropy really 94% of uniform?

G2 reported 8.835 nats = 94.1% of uniform (ln 12002 = 9.393). But the same checkpoint predicts the next token correctly 16.9% of the time. Those two facts sit badly together:
a distribution that is wrong 83% of the time but certain enough to be right 17% of the time should be markedly sharper than uniform on real text.

Two hypotheses, both testable:
  H1  G2 was computed on the six one-word PROBES, where the model has almost no context and SHOULD be near-uniform.
  H2  G2 is right and the model genuinely stays flat even with 128 tokens of context.

Measure entropy on the SAME held-out tokens where accuracy is 16.78%, and on the six probes, and compare.
"""
import sys, json, re, numpy as np
P = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
W = P + "/data/chat/prepared_mix_ctrl_honest"
z = np.load(P + "/lens/runs/chat/scan9_ep1500.npz", allow_pickle=False)
p = {k: z[k].astype(np.float64) for k in z.files if k != "__meta__"}
ids = np.load(W + "/ids_v12000.npy", mmap_mode="r")
words = json.load(open(W + "/vocab_v12000.json")); stoi = {w: i for i, w in enumerate(words)}
V = p["Wa"].shape[1]; H = p["Wh"].shape[0]

def run_state(seq):
    h = np.zeros(H); hs = []
    for i in seq:
        h = np.tanh(p["emb"][i] @ p["Wx"] + h @ p["Wh"] + p["b"]); hs.append(h.copy())
    return np.array(hs)

def logits(hs):
    s = np.sqrt(np.mean(hs ** 2, axis=-1, keepdims=True) + 1e-8)
    return ((hs / s) * p["gain_ro"]) @ p["Wa"] + p["ba"]

def ent(lg):
    m = lg.max(axis=-1, keepdims=True); z2 = lg - m
    lse = m + np.log(np.exp(z2).sum(axis=-1, keepdims=True))
    lp = z2 - lse
    return float(-(np.exp(lp) * lp).sum(axis=-1).mean())

lnV = float(np.log(V))
CH, N = 128, 40
start = int(len(ids) * 0.97)
E, A, tot = 0.0, 0, 0
for c in range(N):
    s = start + c * CH
    x = np.asarray(ids[s:s + CH], dtype=np.int64); y = np.asarray(ids[s + 1:s + CH + 1], dtype=np.int64)
    lg = logits(run_state(x))
    E += ent(lg) * len(y); A += int((lg.argmax(1) == y).sum()); tot += len(y)
E /= tot
print("HELD-OUT REAL TEXT (%d tokens): entropy %.3f nats = %.1f%% of uniform | accuracy %.2f%%" % (tot, E, 100 * E / lnV, 100 * A / tot))
probes = ["hello", "quantum", "sad", "france", "computer", "sea"]
pe = []
for q in probes:
    seq = [stoi.get(t, 0) for t in re.findall(r"[A-Za-z']+|[0-9]+|[^\sA-Za-z0-9]", q.lower())]
    pe.append(ent(logits(run_state(seq))))
print("SIX ONE-WORD PROBES: entropy %.3f nats = %.1f%% of uniform" % (float(np.mean(pe)), 100 * float(np.mean(pe)) / lnV))
print("uniform reference: %.3f nats" % lnV)
print()
print("VERDICT: %s" % ("H1 CONFIRMED - G2's 94% figure came from near-contextless probes; real-text entropy is far lower"
                       if E < 0.8 * lnV else "H2 - the model really does stay near-uniform on real text too"))
print("  entropy on real text %.3f vs reported 8.835 (difference %.3f nats)" % (E, 8.835 - E))
