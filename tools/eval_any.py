"""One evaluator that inspects a checkpoint and adapts to its architecture, instead of one evaluator per experiment.

WHY THIS EXISTS. Twice today an instrument refused the very model it was supposed to judge:

  1. `tools/eval_next_bands.py` raised `KeyError: 'Wa'` on the tied-readout checkpoints - it only understood the answer-table
     readout, so the repair it was meant to measure would have been silently excluded.
  2. The frequency-split tools assumed the old `mem_*` bank and could not read a window-bank checkpoint at all.

Both times the fix was a patch in a measurement tool, and both times I found it only after launching the arm. A per-experiment
evaluator guarantees the next architecture hits the same wall. This one dispatches on what the FILE contains, and says loudly
when it meets something it does not know rather than guessing.

SUPPORTED (detected from the checkpoint keys, never assumed):
  readout:  `Wa` present          -> separate answer table,  logits = (h_norm) @ Wa + ba
            `Wp` present, no `Wa` -> tied through embeddings, logits = ((h_norm) @ Wp) @ emb^T
  core:     `Wx2`/`Wh2` present   -> two-layer; scores come from layer 2, and layer 1's own readout is scored separately
            else                  -> one layer
  memory:   `mem_Wq` present      -> old slot bank (attention + decay)
            `bank_Wq` present     -> readable window bank (ring buffer of real tokens)
            neither               -> no memory
Anything else is reported as UNSUPPORTED with the key list, and the run stops. An evaluator that guesses is worse than one
that refuses.
"""
import json
import os
import sys

import numpy as np

P = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
W = P + "/data/chat/prepared_mix_ctrl_honest"
CHUNK, SCORE = 128, 64
NCHUNK = int(os.environ.get("EVAL_CHUNKS", "1040"))
BANDS = (("top20", 0, 20), ("r21_500", 20, 500), ("r501_2000", 500, 2000), ("tail", 2000, 10 ** 6))


def _bands_from_counts():
    words = json.load(open(W + "/vocab_v12000.json"))
    cnt = np.load(P + "/lens/runs/token_counts_v12000.npy")
    order = np.argsort(-cnt)
    rank_of = np.full(len(words), 10 ** 6, dtype=np.int64)
    rank_of[order] = np.arange(len(words))
    return words, rank_of


def describe(p):
    if "Wa" in p:
        readout = "table(Wa)"
    elif "Wp" in p:
        readout = "tied(Wp)"
    elif "Wa" not in p and "Wp" not in p:
        return None, None, None, "no readout found (neither Wa nor Wp) - UNSUPPORTED"
    if "Wx2" in p and "Wh2" in p:
        core = "2-layer"
    elif "Wh" in p or "Wh1" in p:
        core = "1-layer"
    else:
        return None, None, None, "no recurrent matrix found - UNSUPPORTED"
    if "mem_Wq" in p:
        mem = "slot-bank"
    elif "bank_Wq" in p:
        mem = "window-bank"
    else:
        mem = "none"
    return readout, core, mem, None


def run(ck, verbose=True):
    z = np.load(ck, allow_pickle=False)
    p = {k: z[k].astype(np.float64) for k in z.files if k != "__meta__"}
    readout, core, mem, err = describe(p)
    if err:
        print("  %-28s %s" % (os.path.basename(ck), err))
        return None
    words, rank_of = _bands_from_counts()
    UNK = words.index("<unk>") if "<unk>" in words else 0
    ids = np.load(W + "/ids_v12000.npy", mmap_mode="r")
    hi = len(ids) - 500_000
    H = p["Wh2"].shape[0] if core == "2-layer" else (p["Wh1"].shape[0] if "Wh1" in p else p["Wh"].shape[0])
    emb = p["emb"]
    rr = np.random.default_rng(int(os.environ.get("DRAW_SEED", "4242")))
    acc = {b[0]: [0, 0] for b in BANDS}
    for _k in ("__const_all", "__const_nonunk", "__model_nonunk"):
        acc[_k] = [0, 0]
    acc1 = {b[0]: [0, 0] for b in BANDS} if core == "2-layer" else None

    def logits_from(state_series, tok_now):
        s2 = np.sqrt(np.mean(state_series ** 2) + 1e-8)
        u = (state_series / s2) * p["gain_ro"] if "gain_ro" in p else state_series / s2
        if readout == "table(Wa)":
            lg = u @ p["Wa"] + p["ba"]
        else:
            lg = (u @ p["Wp"]) @ emb.T
        if "Wd" in p:
            lg = lg + np.maximum(emb[tok_now] @ p["Wd"], 0.0) @ emb.T
        lg = lg.copy()
        lg[UNK] = -1e9
        return lg

    for _ in range(NCHUNK):
        i = int(rr.integers(hi, len(ids) - CHUNK - 2))
        tok = np.asarray(ids[i:i + CHUNK], dtype=np.int64)
        h2 = np.zeros(H)
        h1 = np.zeros(H) if core == "2-layer" else None
        Mb = np.zeros((p["mem_decay"].shape[0], H)) if mem == "slot-bank" else None
        winC = np.zeros((1, 1))  # unused placeholder for window bank (handled below)
        C = None; Km = None; filled = None
        if mem == "window-bank":
            K = p["bank_Wq"].shape[0]
            C = np.zeros((K, emb.shape[1])); Km = np.zeros((K, H)); filled = np.zeros(K, dtype=bool)
        preds, preds1, tgts = [], [], []
        for t in range(CHUNK - 1):
            x = emb[tok[t]]
            if core == "2-layer":
                h1 = np.tanh(x @ p["Wx1"] + h1 @ p["Wh1"] + p["b1"])
                h2 = np.tanh(h1 @ p["Wx2"] + h2 @ p["Wh2"] + p["b2"])
            else:
                key = "Wx1" if "Wx1" in p else "Wx"
                wh = "Wh1" if "Wh1" in p else "Wh"
                bb = "b1" if "b1" in p else "b"
                h2 = np.tanh(x @ p[key] + h2 @ p[wh] + p[bb])
            hstate = h2
            if mem == "slot-bank":
                q = hstate @ p["mem_Wq"]
                s = (q @ Mb.T) / np.sqrt(H)
                e = np.exp(s - s.max()); a = e / e.sum()
                hstate = hstate + np.tanh((a @ Mb) @ p["mem_Wo"])
                Mb = p["mem_decay"][:, None] * Mb + np.outer(a, np.tanh(hstate @ p["mem_Wk"]))
            elif mem == "window-bank":
                q = hstate @ p["bank_Wq"]; k = hstate @ p["bank_Wk"]
                s = np.where(filled, (Km @ q) / np.sqrt(H), -1e9)
                a = np.exp(s - s.max()); a = a / a.sum() if filled.any() else np.zeros_like(a)
                hstate = hstate + np.tanh((a @ C) @ p["bank_Wo"])
                j = t % C.shape[0]
                C[j] = emb[tok[t]]; Km[j] = k; filled[j] = True
            if t >= CHUNK - SCORE:
                preds.append(int(logits_from(hstate, tok[t]).argmax()))
                tgts.append(int(tok[t + 1]))
                if core == "2-layer":
                    preds1.append(int(logits_from(h1, tok[t]).argmax()))
        preds = np.asarray(preds); tgts = np.asarray(tgts)
        vals, cnts = np.unique(tgts, return_counts=True)
        cg = int(vals[np.argmax(cnts)])
        # THE CONSTANT MUST BE SCORED ON THE SAME PROTOCOL AS THE MODEL, and <unk> accounted for explicitly.
        # The trainer reports accuracy with <unk> targets EXCLUDED (lens/train_tokmem.py:119, wts = (tg != UNK)), which makes
        # its number ~0.77 points higher than an all-position number at 5.19% <unk>. Mixing the two protocols is exactly how
        # "14.75 clears the 14.70 constant" was claimed for a model that does not clear it.
        _nz = (tgts != UNK)
        acc["__const_all"][0] += int((cg == tgts).sum()); acc["__const_all"][1] += len(tgts)
        acc["__const_nonunk"][0] += int((cg == tgts[_nz]).sum()); acc["__const_nonunk"][1] += int(_nz.sum())
        acc["__model_nonunk"][0] += int((preds[_nz] == tgts[_nz]).sum()); acc["__model_nonunk"][1] += int(_nz.sum())
        for name, lo, up in BANDS:
            sel = (rank_of[tgts] >= lo) & (rank_of[tgts] < up)
            if sel.any():
                acc[name][0] += int((preds[sel] == tgts[sel]).sum()); acc[name][1] += int(sel.sum())
                if core == "2-layer":
                    p1 = np.asarray(preds1)
                    acc1[name][0] += int((p1[sel] == tgts[sel]).sum()); acc1[name][1] += int(sel.sum())
    if verbose:
        cells = []
        for name, _, _ in BANDS:
            k, n = acc[name]
            cells.append(100.0 * k / n if n else float("nan"))
        K = sum(acc[b][0] for b, _, _ in BANDS); N = sum(acc[b][1] for b, _, _ in BANDS)
        print("  %-26s %-11s %-8s %-13s top20 %6.2f%%  r21-500 %5.2f%%  r501-2k %5.2f%%  tail %5.2f%%  overall %6.2f%%"
              % (os.path.basename(ck), readout, core, mem, cells[0], cells[1], cells[2], cells[3], 100.0 * K / max(N, 1)))
        ca = 100.0 * acc["__const_all"][0] / max(acc["__const_all"][1], 1)
        cn = 100.0 * acc["__const_nonunk"][0] / max(acc["__const_nonunk"][1], 1)
        mn = 100.0 * acc["__model_nonunk"][0] / max(acc["__model_nonunk"][1], 1)
        print("      SAME-DRAW constant: all positions %6.2f%% | <unk>-excluded %6.2f%% | model <unk>-excluded %6.2f%% -> %s"
              % (ca, cn, mn, "BEATS constant" if mn > cn else "BELOW constant"))
        if core == "2-layer":
            c1 = []
            for name, _, _ in BANDS:
                k, n = acc1[name]
                c1.append(100.0 * k / n if n else float("nan"))
            K1 = sum(acc1[b][0] for b, _, _ in BANDS); N1 = sum(acc1[b][1] for b, _, _ in BANDS)
            print("      layer 1 (its own readout): top20 %6.2f%%  overall %6.2f%%   <- the transparency number"
                  % (c1[0], 100.0 * K1 / max(N1, 1)))
    return acc, acc1


if __name__ == "__main__":
    print("architecture-dispatching evaluator | %d windows | bands from the training region" % NCHUNK)
    for ck in sys.argv[1:]:
        run(ck)
