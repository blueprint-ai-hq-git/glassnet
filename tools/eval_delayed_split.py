"""Is delayed recall real, or is it just the frequent tokens?

The delay-4 arm reaches 19.57% delayed accuracy against a 14.68% per-window constant baseline. A model can reach a number like that without any memory at all: if the delayed
target is usually one of a handful of very common tokens, then a readout biased toward frequent tokens scores well on exactly those positions and contributes nothing on the rest.

This splits delayed accuracy by the frequency rank of the TARGET token, using ranks computed on the training region of the corpus:
  top-20 targets       the 20 most frequent tokens
  ranks 21-500
  outside top-500      the tail - where a frequency bias cannot help
and reports the same split for the same-window constant predictor.

If the arm's advantage lives almost entirely in the top-20 band and vanishes in the tail, the "delayed recall" is frequency exploitation. If it holds in the tail, it is carrying
real information about which rare token occurred 4 steps back.
"""
import sys, os, json, numpy as np
P = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, P); sys.path.insert(0, P + "/lens")

W = P + "/data/chat/prepared_mix_ctrl_honest"
CHUNK, SCORE = 128, 64
NCHUNK = int(os.environ.get("EVAL_CHUNKS", "104"))

words = json.load(open(W + "/vocab_v12000.json"))
UNK = words.index("<unk>")
ids = np.load(W + "/ids_v12000.npy", mmap_mode="r")
hi = len(ids) - 500000

# frequency ranks over the TRAINING region only, so the split cannot borrow held-out information
tr = np.asarray(ids[:hi])
cnt = np.bincount(tr, minlength=len(words))
order = np.argsort(-cnt)
rank_of = np.full(len(words), 10 ** 6, dtype=np.int64)
rank_of[order] = np.arange(len(words))


def run(ck, delay):
    z = np.load(ck, allow_pickle=False)
    p = {k: z[k].astype(np.float64) for k in z.files if k != "__meta__"}
    H = p["Wh"].shape[0]
    rr = np.random.default_rng(4242)
    bands = {"top20": [0, 0], "r21_500": [0, 0], "tail": [0, 0]}
    const_bands = {"top20": [0, 0], "r21_500": [0, 0], "tail": [0, 0]}
    for _ in range(NCHUNK):
        i = int(rr.integers(hi, len(ids) - CHUNK - 2))
        tok = np.asarray(ids[i:i + CHUNK], dtype=np.int64)
        h = np.zeros(H)
        M = np.zeros((p["mem_decay"].shape[0], H)) if "mem_decay" in p else None
        preds, tgts = [], []
        for t in range(CHUNK - 1):
            h = np.tanh(p["emb"][tok[t]] @ p["Wx"] + h @ p["Wh"] + p["b"])
            if M is not None:
                q = h @ p["mem_Wq"]; s = (q @ M.T) / np.sqrt(H)
                e = np.exp(s - s.max()); a = e / e.sum(); read = a @ M
                h = h + np.tanh(read @ p["mem_Wo"])
                M = p["mem_decay"][:, None] * M + np.outer(a, np.tanh(h @ p["mem_Wk"]))
            if t >= CHUNK - SCORE:
                j = t + 1 - delay
                if j >= 0:
                    s2 = np.sqrt(np.mean(h ** 2) + 1e-8)
                    lg = ((h / s2) * p["gain_ro"]) @ p["Wa"] + p["ba"]
                    if "Wd" in p:
                        lg = lg + np.maximum(p["emb"][tok[t]] @ p["Wd"], 0.0) @ p["emb"].T
                    lg = lg.copy(); lg[UNK] = -1e9
                    preds.append(int(lg.argmax())); tgts.append(int(tok[j]))
        preds = np.asarray(preds); tgts = np.asarray(tgts)
        # this window's own constant guess, for the same-band comparison
        vals, cnts = np.unique(tgts, return_counts=True)
        cguess = int(vals[np.argmax(cnts)])
        for name, lo, up in (("top20", 0, 20), ("r21_500", 20, 500), ("tail", 500, 10 ** 6)):
            sel = (rank_of[tgts] >= lo) & (rank_of[tgts] < up)
            if sel.any():
                bands[name][0] += int((preds[sel] == tgts[sel]).sum()); bands[name][1] += int(sel.sum())
                const_bands[name][0] += int((cguess == tgts[sel]).sum()); const_bands[name][1] += int(sel.sum())
    return bands, const_bands


if __name__ == "__main__":
    delay = int(os.environ.get("DELAY", "4"))
    print("delay %d | %d chunks | frequency ranks computed on the TRAINING region only" % (delay, NCHUNK))
    print("%-30s %10s %10s %10s %10s" % ("checkpoint", "top20", "r21-500", "tail", "tail count"))
    for ck in sys.argv[1:]:
        b, cb = run(ck, delay)
        vals = []
        for name in ("top20", "r21_500", "tail"):
            num, den = b[name]
            vals.append(100.0 * num / den if den else float("nan"))
        print("%-30s %9.2f%% %9.2f%% %9.2f%% %10d" % (os.path.basename(ck), vals[0], vals[1], vals[2], b["tail"][1]))
    print()
    print("same-window constant predictor, same bands (first checkpoint only):")
    b, cb = run(sys.argv[1], delay)
    for name in ("top20", "r21_500", "tail"):
        num, den = cb[name]
        print("  %-10s %6.2f%%  (%d positions)" % (name, 100.0 * num / den if den else float("nan"), den))
