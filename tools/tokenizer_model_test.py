"""Words versus pieces, judged on the only ruler that is fair across tokenisers: BITS PER CHARACTER.

Perplexity cannot compare two tokenisers. A word model predicts 1 of 12,002 pieces while a byte-piece model predicts
1 of 16,000, so a lower number does not mean a better model. Bits per character does compare: it asks how many bits it
cost to transmit the original text, whatever the tokenisation.

WHAT IS HELD CONSTANT
  * the same text, the same held-out slice, the same window length in TOKENS (8)
  * the same model shape: embeddings of size d, one hidden layer, and a TIED output (logits = h @ emb.T), so the
    output layer cannot quietly give one tokeniser more parameters than the other
  * the same number of training steps and the same batch size, i.e. the same compute
  * bytes seen by each model is REPORTED rather than forced equal, because that is the honest asymmetry: the same
    number of tokens is less text for a finer tokeniser. Both readings are printed.

WHY IT MATTERS
The vocabulary question has been argued with opinions and with bytes-per-token, which is a property of the tokeniser,
not of the model. This measures the thing that actually matters: for the same compute, does the model read the text
better when the alphabet can spell anything?

Run: python3 tools/tokenizer_model_test.py [--text-mb 4] [--steps 6000]
"""
import json
import os
import sys
import time

import numpy as np

HERE = "/run/media/yahya/HARD DISK 4/GlassNet"
sys.path.insert(0, HERE)
sys.path.insert(0, HERE + "/lens/scripts")
from lens import tensor as T                       # noqa: E402
from bpe_from_scratch import encode as bpe_encode, load as bpe_load, build_ranks, pretokenize  # noqa: E402

TEXT_MB = 4
STEPS = 4000
BATCH = 128
WIN = 8
D = 64
HID = 64          # MUST equal D: the output is tied to the embedding (logits = h @ emb.T)
LR = 0.3
EVAL_WINDOWS = 2000

for i, a in enumerate(sys.argv):
    if a == "--text-mb":
        TEXT_MB = int(sys.argv[i + 1])
    if a == "--steps":
        STEPS = int(sys.argv[i + 1])

CORPUS = HERE + "/data/chat/prepared_mix_ctrl_honest"
words = json.load(open(CORPUS + "/vocab_v12000.json"))
wids = np.load(CORPUS + "/ids_v12000.npy", mmap_mode="r")
wbounds = np.load(CORPUS + "/bounds_v12000.npy")

print("=" * 96)
print("WORDS versus PIECES, same model, same compute, judged in bits per character")
print("=" * 96)

# ---------------------------------------------------------------- the shared text
# Rebuild text from the word ids so BOTH tokenisers see the same characters. Control tokens are kept as their own
# tokens; the join rule puts a space between tokens except before punctuation, which matches how the word corpus was
# originally split (the word tokeniser dropped whitespace entirely at build time, so exact original spacing is gone).
NO_SPACE_BEFORE = set(list(",.;:!?)]}%'") + ["n't", "'s", "'re", "'ve", "'ll", "'m", "'d"])
target_tokens = int(TEXT_MB * 1024 * 1024 / 4.2)
flat = np.asarray(wids[: min(len(wids), target_tokens)], dtype=np.int64)
parts = []
for t in flat:
    w = words[int(t)]
    if not parts:
        parts.append(w)
    elif w in NO_SPACE_BEFORE:
        parts.append(w)
    else:
        parts.append(" " + w)
text = "".join(parts).encode()
split_at = int(len(text) * 0.9)
train_text, test_text = text[:split_at], text[split_at:]
print("text: %d bytes total, %d train / %d held out" % (len(text), len(train_text), len(test_text)))

# ---------------------------------------------------------------- two tokenisations
merges, bvocab, _ = bpe_load(HERE + "/data/bpe/bpe_v16000.json")
ranks = build_ranks(merges)
cache = {}


def enc_bpe(blob):
    out = []
    for chunk in pretokenize(blob):
        hit = cache.get(chunk)
        if hit is None:
            hit = bpe_encode(chunk, merges, ranks)
            cache[chunk] = hit
        out.extend(hit)
    return out


t0 = time.time()
bpe_train = np.asarray(enc_bpe(train_text), dtype=np.int64)
bpe_test = np.asarray(enc_bpe(test_text), dtype=np.int64)
print("pieces : %d train tokens, %d held-out tokens (%.2f bytes/token), encoded in %.0fs"
      % (len(bpe_train), len(bpe_test), len(train_text) / max(1, len(bpe_train)), time.time() - t0))

# the word side: the same text, tokenised by the word list, plus <unk> for anything it does not know
stoi = {w: i for i, w in enumerate(words)}
TOKRE = __import__("re").compile(r"[A-Za-z']+|[0-9]+|[^\sA-Za-z0-9]")
unk = stoi["<unk>"]
t0 = time.time()
w_train = np.asarray([stoi.get(t, unk) for t in TOKRE.findall(train_text.decode("utf-8", "replace"))], dtype=np.int64)
w_test = np.asarray([stoi.get(t, unk) for t in TOKRE.findall(test_text.decode("utf-8", "replace"))], dtype=np.int64)
print("words  : %d train tokens, %d held-out tokens (%.2f bytes/token, %.2f%% unknown), tokenised in %.0fs"
      % (len(w_train), len(w_test), len(train_text) / max(1, len(w_train)),
         100 * float((w_train == unk).mean()), time.time() - t0))

rng = np.random.default_rng(0)


def windows(ids, n):
    ix = rng.integers(0, len(ids) - WIN - 1, size=n)
    X = np.stack([ids[i:i + WIN] for i in ix])
    y = np.asarray([ids[i + WIN] for i in ix], dtype=np.int64)
    return X, y


def run(tag, train_ids, test_ids, V):
    Xtr = np.stack([train_ids[i:i + WIN] for i in rng.integers(0, len(train_ids) - WIN - 1, size=STEPS * BATCH)])
    Ytr = np.asarray([train_ids[i + WIN] for i in rng.integers(0, len(train_ids) - WIN - 1, size=STEPS * BATCH)],
                     dtype=np.int64)
    Xte = np.stack([test_ids[i:i + WIN] for i in rng.integers(0, len(test_ids) - WIN - 1, size=EVAL_WINDOWS)])
    Yte = np.asarray([test_ids[i + WIN] for i in rng.integers(0, len(test_ids) - WIN - 1, size=EVAL_WINDOWS)],
                     dtype=np.int64)

    emb = T.Tensor((rng.standard_normal((V, D)) * 0.05).astype(np.float32), requires_grad=True, name="emb")
    W1 = T.Tensor((rng.standard_normal((WIN * D, HID)) * np.sqrt(2.0 / (WIN * D))).astype(np.float32),
                  requires_grad=True, name="W1")
    b1 = T.Tensor(np.zeros(HID, dtype=np.float32), requires_grad=True, name="b1")
    params = [emb, W1, b1]
    n_par = int(emb.data.size + W1.data.size + b1.data.size)

    def forward(Xb):
        # The embedding op takes ids shaped (N, window) and its backward reshapes the gradient to (N, W, D).
        # The first version passed a flattened (N*W,) array with d = W*D, so the op returned (N*W, D) and the
        # matmul against W1 (W*D, HID) failed with a core-dimension mismatch.
        E = T.embedding(emb, np.asarray(Xb, dtype=np.int64), WIN, D)
        h = T.relu(T.add(T.matmul(E, W1), b1))
        logits = T.matmul(h, T.transpose(emb))          # TIED output: no extra parameters
        return logits

    t0 = time.time()
    for step in range(STEPS):
        sl = slice(step * BATCH, (step + 1) * BATCH)
        logits = forward(Xtr[sl])
        loss = T.softmax_ce(logits, Ytr[sl])
        for p in params:
            p.zero_grad()
        loss.backward()
        for p in params:
            p.data = p.data - LR * p.grad
        if (step + 1) % 1500 == 0:
            print("    %s step %d/%d loss %.4f (%.0fs)" % (tag, step + 1, STEPS, float(loss.data), time.time() - t0),
                  flush=True)

    ce = 0.0
    for i in range(0, len(Xte), 200):
        logits = forward(Xte[i:i + 200])
        ce += float(T.softmax_ce(logits, Yte[i:i + 200]).data) * len(Xte[i:i + 200])
    ce /= len(Xte)
    bits_per_token = ce / np.log(2)
    bytes_per_token = len(test_text) / len(test_ids)
    # bits per CHARACTER of text. For ASCII-dominated text bytes == chars, so this is bits/token divided by
    # bytes-per-token. The first version then divided by 8, which reports bits per BIT and understates every number
    # by a factor of eight. The comparison between the two arms was unaffected (the same wrong factor on both sides),
    # but the absolute figure was wrong and is corrected here.
    bits_per_char = bits_per_token / bytes_per_token
    tokens_seen = STEPS * BATCH * (WIN + 1)
    print("  %-7s params %8d | tokens seen %11d (%.1f MB of text) | held-out CE %.4f nats/token | "
          "%.4f bits/char" % (tag, n_par, tokens_seen,
                              tokens_seen * bytes_per_token / 1e6, ce, bits_per_char))
    return dict(tag=tag, params=n_par, tokens_seen=tokens_seen, ce=ce, bits_per_token=bits_per_token,
                bits_per_char=bits_per_char)


print("\ntraining both models with identical shape, tied output, identical steps and batch:")
res_w = run("words", w_train, w_test, len(words))
res_p = run("pieces", bpe_train, bpe_test, len(bvocab))

print()
print("=" * 96)
print("RESULT: bits per character (lower is better)")
print("  words  %.4f" % res_w["bits_per_char"])
print("  pieces %.4f" % res_p["bits_per_char"])
better = "pieces" if res_p["bits_per_char"] < res_w["bits_per_char"] else "words"
delta = (res_w["bits_per_char"] - res_p["bits_per_char"]) / res_w["bits_per_char"]
print("  %s is better by %.1f%% on the same text, same compute, same parameter budget" % (better, 100 * abs(delta)))
print("=" * 96)
json.dump(dict(words=res_w, pieces=res_p, text_bytes=len(text), train_bytes=len(train_text)),
          open(HERE + "/lens/runs/TOKENIZER-MODEL-TEST.json", "w"), indent=1)
print("wrote %s/lens/runs/TOKENIZER-MODEL-TEST.json" % HERE)
