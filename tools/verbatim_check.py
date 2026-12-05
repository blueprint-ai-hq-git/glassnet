ROOT = os.path.dirname(os.path.abspath(__file__))  # resolved from this file; no machine path
import os
"""Is the loop memorised training text, or generated? Exact test, not a paraphrase.

Two claims have been falsified today: corpus repetition rate, and boilerplate density. The remaining explanation is
that the model memorised specific sequences - it saw the same corpus many more times than the merged model (2,000,000
windows of 32 tokens is 64M tokens of context against a 38.8M-token corpus: about 1.65 passes, versus 0.22 passes over
the 294M-token merged corpus).

So: hash every 16-token sequence of the training corpus, then ask how much of each generated continuation appears
VERBATIM in the training data. Exact membership, no sampling, no fuzzy matching.

PREDICTION, before measuring: at least half of the generated 16-token windows from the conversational model will be
verbatim training text, and the fraction for the merged-corpus model will be lower.
"""
import hashlib, json, re, sys
import numpy as np

CORPUS = sys.argv[1] if len(sys.argv) > 1 else "ROOT/data/chat/prepared_ext_honest"
CKS = sys.argv[2:] or ["ROOT/lens/runs/chat/talk_ext_d512_s0_best.npz"]
K = 16
ids = np.load(CORPUS + "/ids_v12000.npy", mmap_mode="r")
vocab = json.load(open(CORPUS + "/vocab_v12000.json"))
n = ids.shape[0]
print("PREDICTION (before measuring): >=50%% of generated %d-gram windows are verbatim training text for the" % K)
print("conversational model, and less for the merged model.")
print()
# rolling polynomial hash in uint64, chunked so memory stays small
W = np.random.default_rng(1234).integers(1, 2**31, size=K, dtype=np.uint64)
hashes = []
CH = 4_000_000
for s in range(0, n - K, CH):
    blk = np.asarray(ids[s:s + CH + K], dtype=np.int64)
    if len(blk) < K + 1:
        break
    win = np.lib.stride_tricks.sliding_window_view(blk, K)[:CH].astype(np.uint64)
    hv = (win * W).sum(1)
    hashes.append(hv)
H = np.sort(np.concatenate(hashes))
print("training corpus: %d tokens, %d distinct %d-gram hashes indexed" % (n, H.size, K))


def verbatim_fraction(gen_ids):
    g = np.asarray(gen_ids, dtype=np.int64)
    if len(g) < K:
        return float("nan"), 0
    win = np.lib.stride_tricks.sliding_window_view(g, K).astype(np.uint64)
    hv = (win * W).sum(1)
    pos = np.searchsorted(H, hv)
    hit = (pos < H.size) & (H[np.clip(pos, 0, H.size - 1)] == hv)
    return float(hit.mean()), int(len(hv))


sys.path.insert(0, ROOT)
from lens import api as L
stoi = {w: i for i, w in enumerate(vocab)}
UNK = vocab.index("<unk>")
PROMPTS = ["hello , how are you ?", "what is your name ?", "the capital of france is", "two plus two equals",
           "i feel sad because", "the sea is", "how do i boil an egg ?", "what is 7 times 8 ?"]
for ck in CKS:
    m = L.load(ck, device="cpu")
    if m.V != len(vocab):
        print("  %s SKIPPED: vocab %d != corpus %d" % (ck.split("/")[-1], m.V, len(vocab)))
        continue
    fr, tot = [], 0
    for q in PROMPTS:
        ids_q = [stoi.get(t, UNK) for t in re.findall(r"[A-Za-z']+|[0-9]+|[^\sA-Za-z0-9]", q.lower())]
        out = list(ids_q)
        for _ in range(24):
            win = np.asarray(out[-m.W:], dtype=np.int64)
            win = np.concatenate([np.zeros(m.W - len(win), dtype=np.int64), win])
            lg = np.asarray(m.forward(win[None, :])["logits"].data, dtype=np.float64).reshape(-1)[:len(vocab)]
            lg[UNK] = -1e9
            out.append(int(np.argmax(lg)))
        f, t = verbatim_fraction(out[len(ids_q):])
        if not np.isnan(f):
            fr.append(f); tot += t
    print("%-30s verbatim %d-gram windows: %5.1f%%  (%d windows over %d prompts)"
          % (ck.split("/")[-1], K, 100 * float(np.mean(fr)), tot, len(PROMPTS)))
