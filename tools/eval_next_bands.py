"""Next-token accuracy split by how frequent the TARGET is, with a per-window constant baseline.

Why this exists: a single accuracy number cannot show whether a training method helped the thing it was aimed at. The rarity-weighted loss is aimed at
infrequent tokens, so it has to be scored on infrequent tokens, against the same trivial predictor, on the same windows.

Four bands by frequency rank of the target token (ranks computed on the TRAINING region only, so nothing is borrowed from held-out):
  top-20 | ranks 21-500 | ranks 501-2000 | tail (rank > 2000)

Usage: eval_next_bands.py <checkpoint.npz> [...]
Window count comes from EVAL_CHUNKS (default 1040 - the low-N band numbers were shown to be unreliable at 104).
"""
import json, os, sys
import numpy as np

P = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
W = P + "/data/chat/prepared_mix_ctrl_honest"
CHUNK, SCORE = 128, 64
NCHUNK = int(os.environ.get("EVAL_CHUNKS", "1040"))

words = json.load(open(W + "/vocab_v12000.json"))
UNK = words.index("<unk>") if "<unk>" in words else 0
ids = np.load(W + "/ids_v12000.npy", mmap_mode="r")
hi = len(ids) - 500_000
cnt = np.load(P + "/lens/runs/token_counts_v12000.npy")
order = np.argsort(-cnt)
rank_of = np.full(len(words), 10 ** 6, dtype=np.int64)
rank_of[order] = np.arange(len(words))

BANDS = (("top20", 0, 20), ("r21_500", 20, 500), ("r501_2000", 500, 2000), ("tail", 2000, 10 ** 6))


def run(ck):
    z = np.load(ck, allow_pickle=False)
    p = {k: z[k].astype(np.float64) for k in z.files if k != "__meta__"}
    H = p["Wh"].shape[0]
    rr = np.random.default_rng(4242)
    acc = {b[0]: [0, 0] for b in BANDS}
    con = {b[0]: [0, 0] for b in BANDS}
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
                s2 = np.sqrt(np.mean(h ** 2) + 1e-8)
                # TWO READOUTS MUST BE UNDERSTOOD, not just the one this tool was written against (2026-11-19):
                #   untied : logits = (h/s * gain) @ Wa + ba                      (H -> V answer table)
                #   tied   : logits = ((h/s * gain) @ Wp) @ emb^T                  (state -> embedding space -> shared table)
                # The evaluator raised KeyError 'Wa' on a tied checkpoint and would have silently excluded the very model the
                # repair produced. An instrument that only knows the old architecture cannot judge the new one.
                if "Wa" in p:
                    lg = ((h / s2) * p["gain_ro"]) @ p["Wa"] + p["ba"] if "gain_ro" in p else h @ p["Wa"] + p["ba"]
                else:
                    lg = (((h / s2) * p["gain_ro"]) @ p["Wp"]) @ p["emb"].T
                if "Wd" in p:
                    lg = lg + np.maximum(p["emb"][tok[t]] @ p["Wd"], 0.0) @ p["emb"].T
                lg = lg.copy(); lg[UNK] = -1e9
                preds.append(int(lg.argmax())); tgts.append(int(tok[t + 1]))
        preds = np.asarray(preds); tgts = np.asarray(tgts)
        vals, cnts = np.unique(tgts, return_counts=True)
        cguess = int(vals[np.argmax(cnts)])
        for name, lo, up in BANDS:
            sel = (rank_of[tgts] >= lo) & (rank_of[tgts] < up)
            if sel.any():
                acc[name][0] += int((preds[sel] == tgts[sel]).sum()); acc[name][1] += int(sel.sum())
                con[name][0] += int((cguess == tgts[sel]).sum()); con[name][1] += int(sel.sum())
    return acc, con


if __name__ == "__main__":
    print("next-token accuracy by target frequency band | %d windows | ranks from the training region" % NCHUNK)
    print("%-30s %9s %9s %9s %9s   %9s %9s" % ("checkpoint", "top20", "r21-500", "r501-2k", "TAIL", "overall", "const_ov"))
    for ck in sys.argv[1:]:
        acc, con = run(ck)
        cells = []
        for name, _, _ in BANDS:
            k, n = acc[name]
            cells.append(100.0 * k / n if n else float("nan"))
        K = sum(acc[b][0] for b, _, _ in BANDS); N = sum(acc[b][1] for b, _, _ in BANDS)
        CK = sum(con[b][0] for b, _, _ in BANDS)
        print("%-30s %8.2f%% %8.2f%% %8.2f%% %8.2f%%   %8.2f%% %8.2f%%"
              % (os.path.basename(ck), cells[0], cells[1], cells[2], cells[3], 100.0 * K / max(N, 1), 100.0 * CK / max(N, 1)))
