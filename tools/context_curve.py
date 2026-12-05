"""How much context does the model actually use? The published cards say "context window 32 tokens" - that number was inherited, not measured.

The architecture is recurrent: h_t = tanh(x_t Wx + h_{t-1} Wh + b), and the readout scores the NEXT token from h_t. There is no hard window in the forward pass, so the honest
question is not "what is the maximum length" but "how much preceding context changes the answer, and for how long does accuracy keep improving".

METHOD: for each context length L in 8..128, feed exactly L tokens and score the prediction for the next token at the final position, over the SAME 1500 chunks drawn from the
held-out region. Accuracy at L=1 is the no-context floor (the model sees only the current token); any improvement above that is what context buys.
"""
import sys, json, numpy as np
P = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
W = P + "/data/chat/prepared_mix_ctrl_honest"
words = json.load(open(W + "/vocab_v12000.json")); UNK = words.index("<unk>")
ids = np.load(W + "/ids_v12000.npy", mmap_mode="r")
CK = sys.argv[1] if len(sys.argv) > 1 else P + "/lens/runs/chat/scan9_ep1500.npz"
z = np.load(CK, allow_pickle=False)
p = {k: z[k].astype(np.float64) for k in z.files if k != "__meta__"}
H = p["Wh"].shape[0]
train_hi = len(ids) - 500_000
LS = [1, 2, 4, 8, 16, 32, 64, 128]
N = 1500
rng = np.random.default_rng(11)
starts = [int(rng.integers(train_hi, len(ids) - 200)) for _ in range(N)]

def score(L):
    ok = 0; tot = 0
    for s0 in starts:
        toks = np.asarray(ids[s0:s0 + L + 1], dtype=np.int64)
        if len(toks) < L + 1:
            continue
        h = np.zeros(H)
        for j in range(L):
            h = np.tanh(p["emb"][toks[j]] @ p["Wx"] + h @ p["Wh"] + p["b"])
        s = np.sqrt(np.mean(h ** 2) + 1e-8)
        lg = ((h / s) * p["gain_ro"]) @ p["Wa"] + p["ba"]
        if "Wd" in p:
            lg = lg + np.maximum(p["emb"][toks[L - 1]] @ p["Wd"], 0.0) @ p["emb"].T
        lg = lg.copy(); lg[UNK] = -1e9
        ok += int(int(lg.argmax()) == int(toks[L])); tot += 1
    return 100.0 * ok / tot, tot

print("checkpoint %s | scoring the NEXT token at the last position | %d chunks per length" % (CK.split("/")[-1], N))
print()
print("%6s %10s %8s" % ("L", "accuracy", "vs L=1"))
base = None
rows = []
for L in LS:
    a, tot = score(L)
    if base is None:
        base = a
    rows.append((L, a, a - base))
    print("%6d %9.2f%% %+7.2f" % (L, a, a - base))
print()
best = max(rows, key=lambda r: r[1])
print("best length: L=%d at %.2f%% | gain over no-context %.2f points" % (best[0], best[1], best[2]))
l32 = [r for r in rows if r[0] == 32][0]
print("at L=32: %.2f%% (%.2f of the total gain available at the best length)" % (
    l32[1], 100 * (l32[2] / best[2]) if best[2] else float("nan")))
print()
print("READING: if accuracy keeps rising past L=32, the published '32-token context' figure understates the model. If it plateaus at or before 32, that figure is right by accident.")
