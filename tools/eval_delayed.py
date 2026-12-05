"""Evaluate a demand-trained arm on the task it was ACTUALLY trained for, against a real baseline.

WHY THIS EXISTS. The k=16 memory probe scores the model's NEXT-TOKEN logits at each position, which is the task the earlier arms were trained on. The TGT_DELAY arms are trained to
emit tok[t+1-16] at position t. Scoring them with a next-token probe measures something they were not asked to do, so it is not evidence either way about whether demand worked.

IMPLEMENTATION IS COPIED FROM THE TRAINER'S OWN TRAINING PATH - no new win. Same recurrence, same readout, same target offset. The baseline to beat is NOT chance (1/12002 = 0.008%):
always emitting the most frequent corpus token scores 5.3406%, measured on this corpus. A delayed accuracy at or below that number demonstrates nothing.

Reports, on held-out text (the last EVAL_CHUNKS windows, same region the trainer holds out):
  delayed accuracy     - argmax at position t vs the token 16 steps back
  constant baseline    - the most frequent token in the same scored sample, for a same-sample baseline
  next-token accuracy  - for reference, so the two measures can be compared side by side
"""
import sys, os, json, numpy as np
P = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, P); sys.path.insert(0, P + "/lens")

W = P + "/data/chat/prepared_mix_ctrl_honest"
CHUNK, SCORE = 128, 64
DELAY = int(os.environ.get("DELAY", "16"))
NCHUNK = int(os.environ.get("EVAL_CHUNKS", "104"))

words = json.load(open(W + "/vocab_v12000.json"))
UNK = words.index("<unk>")
ids = np.load(W + "/ids_v12000.npy", mmap_mode="r")
hi = len(ids) - 500000


def load(ck):
    z = np.load(ck, allow_pickle=False)
    return {k: z[k].astype(np.float64) for k in z.files if k != "__meta__"}


def run(ck, n=NCHUNK, delay=DELAY):
    p = load(ck)
    H = p["Wh"].shape[0]
    rr = np.random.default_rng(4242)          # same windows for every checkpoint compared
    ok_d = ok_n = tot = 0
    preds_d, targets_d = [], []
    for _ in range(n):
        i = int(rr.integers(hi, len(ids) - CHUNK - 2))
        tok = np.asarray(ids[i:i + CHUNK], dtype=np.int64)
        h = np.zeros(H)
        M = np.zeros((p["mem_decay"].shape[0], H)) if "mem_decay" in p else None   # the bank starts EMPTY for every window, as in training
        for t in range(CHUNK - 1):
            h = np.tanh(p["emb"][tok[t]] @ p["Wx"] + h @ p["Wh"] + p["b"])
            if M is not None:
                # the bank is part of the forward pass in training, so it must be here too, with the same update order
                q = h @ p["mem_Wq"]; s = (q @ M.T) / np.sqrt(H)
                e = np.exp(s - s.max()); a = e / e.sum(); read = a @ M
                act = np.tanh(read @ p["mem_Wo"]); h = h + act
                M = p["mem_decay"][:, None] * M + np.outer(a, np.tanh(h @ p["mem_Wk"]))
            if t >= CHUNK - SCORE:
                s2 = np.sqrt(np.mean(h ** 2) + 1e-8)
                lg = ((h / s2) * p["gain_ro"]) @ p["Wa"] + p["ba"]
                if "Wd" in p:
                    lg = lg + np.maximum(p["emb"][tok[t]] @ p["Wd"], 0.0) @ p["emb"].T
                lg = lg.copy(); lg[UNK] = -1e9
                pred = int(lg.argmax())
                j = t + 1 - delay
                if j >= 0:
                    targets_d.append(int(tok[j])); preds_d.append(pred)
                    ok_d += int(pred == tok[j])
                    ok_n += int(pred == int(tok[t + 1]))
                    tot += 1
    # same-sample constant baseline: always predict the most frequent target in this sample
    if targets_d:
        vals, cnts = np.unique(np.asarray(targets_d), return_counts=True)
        const = float(cnts.max()) / len(targets_d)
    else:
        const = float("nan")
    return 100.0 * ok_d / max(1, tot), 100.0 * ok_n / max(1, tot), 100.0 * const, tot


# FREQUENCY BANDS ARE PART OF THE REPORT, NOT AN OPTION.
# A pooled delayed-accuracy number is dominated by the 20 most frequent tokens - they are half the scored positions - so a pooled gain can appear
# with literally zero ability on rare tokens. That happened here (47.30% pooled, 0 of 888 rare-token recalls) and three published claims had to be
# withdrawn. The fix is structural: this evaluator now prints the bands beside the pooled number, every time, so the pooled figure cannot be read
# on its own. See docs/history/DEMAND-MEMORY-WITHDRAWN.md.
def _bands(ck, delay, n):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import importlib.util
    spec = importlib.util.spec_from_file_location("_split", os.path.join(os.path.dirname(os.path.abspath(__file__)), "eval_delayed_split.py"))
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    b, _cb = mod.run(ck, delay)
    out = {}
    for k in ("top20", "r21_500", "tail"):
        num, den = b[k]
        out[k] = (100.0 * num / den if den else float("nan"), den)
    return out


if __name__ == "__main__":
    print("delay %d | %d chunks x %d scored | baseline to beat: 5.3406%% (most frequent corpus token)" % (DELAY, NCHUNK, SCORE))
    print("%-30s %11s %10s %10s %10s %10s" % ("checkpoint", "POOLED", "next-tok", "top-20", "r21-500", "TAIL"))
    for ck in sys.argv[1:]:
        a, b, c, n = run(ck)
        try:
            bd = _bands(ck, DELAY, NCHUNK)
            bands = "%9.2f%% %9.2f%% %9.2f%%" % (bd["top20"][0], bd["r21_500"][0], bd["tail"][0])
        except Exception as e:
            bands = "   BANDS FAILED (%s)" % type(e).__name__
        print("%-30s %10.2f%% %9.2f%% %s  (%d scored)" % (os.path.basename(ck), a, b, bands, n))
    print()
    print("READ THE TAIL COLUMN. Pooled accuracy is dominated by the top-20 tokens; the tail (rank > 500) is where delayed recall would have to show.")
