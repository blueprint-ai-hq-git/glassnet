"""Three tokenisations, one model shape, one ruler: bits per character, plus the cost nobody counts (tokens).

Arms:
  words   the 12,002-word list, unknown words become <unk> (the current pipeline)
  pieces  16,000-entry byte-level BPE (no unknown possible)
  hybrid  word ids for known words, byte tokens only for words the list is missing

WHY THIS TEST EXISTS
The hybrid gate showed the trade but not the consequences: on in-domain text it needs ~18% MORE tokens than the word
list (P1 failed, my prediction was 0.5%) because each missing word costs about six byte tokens instead of one. What it
buys is that 2.82% of positions stop being `<unk>`. Whether that removal is worth 18% more training tokens per
character is exactly the sort of question that must be measured, not argued.

PREDICTIONS, recorded before the run:
  H1 hybrid bits/char is BETTER than words, despite costing 18% more tokens per character, because those 2.82% of
     positions stop being unpredictable noise.
  H2 pieces bits/char is WORSE than words, matching the 10.9% measured earlier at a smaller budget.
  Falsifier: if hybrid bits/char is worse than words, then replacing destroyed tokens with spelled tokens does not pay
     for itself and the vocabulary question should be left alone until the model is much stronger.
"""
import gzip
import json
import os
import re
import sys
import time

import numpy as np

HERE = "/run/media/yahya/HARD DISK 4/GlassNet"
sys.path.insert(0, HERE)
sys.path.insert(0, HERE + "/lens/scripts")
from lens import tensor as T                                    # noqa: E402
from bpe_from_scratch import encode as bpe_encode, load as bpe_load, build_ranks, pretokenize  # noqa: E402

STEPS = int(os.environ.get("TOK3_STEPS", "4000"))
BATCH = 128
WIN = 8
D = 64
HID = 64
LR = 0.3
EVAL = 1500

CORPUS = HERE + "/data/chat/prepared_mix_ctrl_honest"
words = json.load(open(CORPUS + "/vocab_v12000.json"))
STOI = {w: i for i, w in enumerate(words)}
UNK = STOI["<unk>"]
TOKEN_RE = re.compile(r"[A-Za-z']+|[0-9]+|[^\sA-Za-z0-9]")
BYTE_BASE = len(words)

rng = np.random.default_rng(1)

# ---------------------------------------------------------------- the shared text
wids = np.load(CORPUS + "/ids_v12000.npy", mmap_mode="r")
NO_SPACE_BEFORE = set(list(",.;:!?)]}%'") + ["n't", "'s", "'re", "'ve", "'ll", "'m", "'d"])
n_words = int(4 * 1024 * 1024 / 4.2)
parts = []
for t in np.asarray(wids[:n_words], dtype=np.int64):
    w = words[int(t)]
    parts.append(w if (not parts or w in NO_SPACE_BEFORE) else " " + w)
text = "".join(parts).encode()
cut = int(len(text) * 0.9)
train_text, test_text = text[:cut], text[cut:]
print("text %d bytes (%d train / %d held out)" % (len(text), len(train_text), len(test_text)), flush=True)

# ---------------------------------------------------------------- tokenisations
merges, bvocab, _ = bpe_load(HERE + "/data/bpe/bpe_v16000.json")
ranks = build_ranks(merges)
cache = {}


def enc_pieces(blob):
    out = []
    for chunk in pretokenize(blob):
        hit = cache.get(chunk)
        if hit is None:
            hit = bpe_encode(chunk, merges, ranks)
            cache[chunk] = hit
        out.extend(hit)
    return out


def enc_words(blob):
    return [STOI.get(t.lower(), UNK) for t in TOKEN_RE.findall(blob.decode("utf-8", "replace"))]


def enc_hybrid(blob):
    out = []
    for t in TOKEN_RE.findall(blob.decode("utf-8", "replace")):
        t = t.lower()
        i = STOI.get(t)
        if i is not None:
            out.append(i)
        else:
            out.extend(BYTE_BASE + b for b in t.encode("utf-8"))
    return out


ARMS = [("words", enc_words, len(words)), ("pieces", enc_pieces, len(bvocab)), ("hybrid", enc_hybrid, len(words) + 256)]
data = {}
for tag, fn, V in ARMS:
    t0 = time.time()
    tr = np.asarray(fn(train_text), dtype=np.int64)
    te = np.asarray(fn(test_text), dtype=np.int64)
    data[tag] = (tr, te)
    print("  %-7s train %8d tokens (%.2f bytes/token, %.2f%% of tokens are single bytes) | held-out %7d | %.0fs"
          % (tag, len(tr), len(train_text) / len(tr), 100 * float((tr >= BYTE_BASE).mean()) if tag != "pieces" else 0.0,
             len(te), time.time() - t0), flush=True)


def run(tag, V):
    tr, te = data[tag]
    Xtr = np.stack([tr[i:i + WIN] for i in rng.integers(0, len(tr) - WIN - 1, size=STEPS * BATCH)])
    Ytr = np.asarray([tr[i + WIN] for i in rng.integers(0, len(tr) - WIN - 1, size=STEPS * BATCH)], dtype=np.int64)
    Xte = np.stack([te[i:i + WIN] for i in rng.integers(0, len(te) - WIN - 1, size=EVAL)])
    Yte = np.asarray([te[i + WIN] for i in rng.integers(0, len(te) - WIN - 1, size=EVAL)], dtype=np.int64)

    emb = T.Tensor((rng.standard_normal((V, D)) * 0.05).astype(np.float32), requires_grad=True, name="emb")
    W1 = T.Tensor((rng.standard_normal((WIN * D, HID)) * np.sqrt(2.0 / (WIN * D))).astype(np.float32),
                  requires_grad=True, name="W1")
    b1 = T.Tensor(np.zeros(HID, dtype=np.float32), requires_grad=True, name="b1")
    params = [emb, W1, b1]

    def fwd(Xb):
        E = T.embedding(emb, np.asarray(Xb, dtype=np.int64), WIN, D)
        h = T.relu(T.add(T.matmul(E, W1), b1))
        return T.matmul(h, T.transpose(emb))

    t0 = time.time()
    for step in range(STEPS):
        sl = slice(step * BATCH, (step + 1) * BATCH)
        loss = T.softmax_ce(fwd(Xtr[sl]), Ytr[sl])
        for p in params:
            p.zero_grad()
        loss.backward()
        for p in params:
            p.data = p.data - LR * p.grad
        if (step + 1) % 1500 == 0:
            print("    %-7s step %d/%d loss %.4f (%.0fs)" % (tag, step + 1, STEPS, float(loss.data), time.time() - t0),
                  flush=True)
    ce = 0.0
    for i in range(0, len(Xte), 150):
        ce += float(T.softmax_ce(fwd(Xte[i:i + 150]), Yte[i:i + 150]).data) * len(Xte[i:i + 150])
    ce /= len(Xte)
    bits_per_token = ce / np.log(2)
    bytes_per_token = len(test_text) / len(te)
    bits_per_char = bits_per_token / bytes_per_token
    print("  %-7s params %8d | held-out CE %.4f nats/token | %.4f bits/char | tokens per char %.4f"
          % (tag, int(emb.data.size + W1.data.size + b1.data.size), ce, bits_per_char, 1.0 / bytes_per_token),
          flush=True)
    return dict(tag=tag, ce=ce, bits_per_char=bits_per_char, bytes_per_token=bytes_per_token)


print("\ntraining three models with identical shape, tied output, identical steps and batch:", flush=True)
res = {}
for tag, _, V in ARMS:
    res[tag] = run(tag, V)

print()
print("=" * 96)
print("bits per character (lower is better)     and the cost in tokens (lower is faster to train)")
for tag in ("words", "pieces", "hybrid"):
    r = res[tag]
    print("  %-7s %8.4f bits/char   %8.4f tokens/char" % (tag, r["bits_per_char"], 1.0 / r["bytes_per_token"]))
print()
print("H1 hybrid beats words on bits/char      : %s" % ("PASS" if res["hybrid"]["bits_per_char"] < res["words"]["bits_per_char"] else "FAIL"))
print("H2 pieces worse than words on bits/char : %s" % ("PASS" if res["pieces"]["bits_per_char"] > res["words"]["bits_per_char"] else "FAIL"))
json.dump({k: v for k, v in res.items()}, open(HERE + "/lens/runs/TOKENS3.json", "w"), indent=1)
print("wrote %s/lens/runs/TOKENS3.json" % HERE)
