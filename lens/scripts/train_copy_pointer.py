"""Does an explicit POINTER make copying learnable? Same task, same steps, one change.

The no-pointer run scored 17.5% on taught words and 0.0% on held-out words while the loss fell from 6.86 to 1.73
(docs/history/COPY-TASK-STRUCTURAL.md). That is memorising the answer list, not learning the operation, because the
architecture flattens the window through a gated mix and has no way to select one position.

THE CHANGE, and it is deliberately small and readable
  scores  = every position's embedding compared with the LAST position's embedding   (N, W)
  alpha   = softmax over the W positions                                            (N, W)
  pointer = alpha-weighted sum of position embeddings                               (N, D)
  logits  = pointer @ emb.T  +  relu(flat window @ W1) @ emb.T
            ^ copy path         ^ ordinary mixed path

The pointer output is TIED to the embedding table, so "attend to position t" literally means "output the token at
position t". alpha is the readable object: a person can see which position it copied, which is what explain() needs.

PREDICTIONS, recorded before the run (same as the copy-task header):
  C1 taught words >= 60%      (the no-pointer arm reached 17.5%)
  C2 held-out words >= 30%    (the no-pointer arm stayed at 0.0% at every checkpoint - the real test)
  C3 the pointer actually looks at the answer: mean alpha on the answer position above 0.5, i.e. it points at the word
     rather than at the question mark.

Run: python3 lens/scripts/train_copy_pointer.py --steps 3000 --lr 0.3
"""
import argparse
import json
import os
import re
import sys

import numpy as np

HERE = "/run/media/yahya/HARD DISK 4/GlassNet"
CORPUS = HERE + "/data/chat/prepared_mix_ctrl_honest"
sys.path.insert(0, HERE)
from lens import tensor as T        # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--steps", type=int, default=3000)
ap.add_argument("--batch", type=int, default=256)
ap.add_argument("--lr", type=float, default=0.3)
ap.add_argument("--d", type=int, default=64)
ap.add_argument("--window", type=int, default=32)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", default="copy_ptr_s0")
a = ap.parse_args()

words = json.load(open(CORPUS + "/vocab_v12000.json"))
stoi = {w: i for i, w in enumerate(words)}
TOKEN_RE = re.compile(r"[A-Za-z']+|[0-9]+|[^\sA-Za-z0-9]")
rng = np.random.default_rng(a.seed)
V, W, D = len(words), a.window, a.d

alpha_words = [w for w in words if re.fullmatch(r"[a-z]{4,10}", w)]
rng.shuffle(alpha_words)
half = len(alpha_words) // 2
TAUGHT, HELD = alpha_words[:half], alpha_words[half:]

print("=" * 96)
print("POINTER COPY MODEL - taught words %d, held-out words %d, d=%d, window=%d" % (len(TAUGHT), len(HELD), D, W))
print("=" * 96)


def encode(text):
    return [stoi.get(t.lower(), stoi["<unk>"]) for t in TOKEN_RE.findall(text)]


def make_items(ws, n, seed):
    r = np.random.default_rng(seed)
    X = np.zeros((n, W), dtype=np.int64)
    Y = np.zeros(n, dtype=np.int64)
    ans_pos = np.zeros(n, dtype=np.int64)
    for i in range(n):
        w = ws[int(r.integers(0, len(ws)))]
        form = int(r.integers(0, 3))
        if form == 0:
            prompt = f"<|im_start|> user the secret word is {w} . what is the secret word ? <|im_start|> assistant"
        elif form == 1:
            filler = " ".join(ws[int(r.integers(0, len(ws)))] for _ in range(int(r.integers(0, 4))))
            prompt = f"<|im_start|> user remember this word : {w} . {filler} repeat it . <|im_start|> assistant"
        else:
            prompt = f"<|im_start|> user copy this word : {w} <|im_start|> assistant"
        ids = encode(prompt)[-W:]
        X[i, W - len(ids):] = ids
        Y[i] = stoi[w]
        # where the answer word sits in the window: the LAST occurrence of that token
        where = np.where(ids == Y[i])[0]
        ans_pos[i] = (W - len(ids) + (where[-1] if len(where) else 0))
    return X, Y, ans_pos


Xtr, Ytr, _ = make_items(TAUGHT, 4000, seed=1)
Xta, Yta, Pta = make_items(TAUGHT, 600, seed=2)
Xhe, Yhe, Phe = make_items(HELD, 600, seed=3)

emb = T.Tensor((rng.standard_normal((V, D)) * 0.05).astype(np.float32), requires_grad=True, name="emb")
W1 = T.Tensor((rng.standard_normal((W * D, D)) * np.sqrt(2.0 / (W * D))).astype(np.float32), requires_grad=True,
              name="W1")
b1 = T.Tensor(np.zeros(D, dtype=np.float32), requires_grad=True, name="b1")
params = [emb, W1, b1]
print("parameters: %d (emb %.2fM + W1 %.4fM + b1)" % (sum(int(p.data.size) for p in params), emb.data.size / 1e6,
                                                      W1.data.size / 1e6))


def forward(Xb):
    ids = np.asarray(Xb, dtype=np.int64)
    n = len(ids)
    E = T.reshape(T.embedding(emb, ids, W, D), (n, W, D))
    # the query is the last position: "I am about to answer, which position holds what I need?"
    q = T.reshape(T.embedding(emb, ids[:, -1:], 1, D), (n, 1, D))
    scores = T.reshape(T.bmm3(E, q, trans_b=True), (n, W))
    alpha = T.softmax_rows(scores)                                  # readable pointer weights
    pointer = T.reshape(T.bmm3(T.reshape(alpha, (n, 1, W)), E), (n, D))
    logits_ptr = T.matmul(pointer, T.transpose(emb))                # tied: attend to t = output token t
    flat = T.reshape(E, (n, W * D))
    h = T.relu(T.add(T.matmul(flat, W1), b1))
    logits_mix = T.matmul(h, T.transpose(emb))
    return T.add(logits_ptr, logits_mix), alpha


def evaluate(X, Y, P, tag):
    hits = 0
    alpha_on_answer = []
    for i in range(0, len(X), 150):
        logits, alpha = forward(X[i:i + 150])
        lg = np.asarray(T.backend.to_cpu(logits.data), dtype=np.float64)
        hits += int((lg.argmax(axis=1) == Y[i:i + 150]).sum())
        al = np.asarray(T.backend.to_cpu(alpha.data), dtype=np.float64)
        for r in range(len(al)):
            alpha_on_answer.append(float(al[r, P[i + r]]))
    acc = 100.0 * hits / len(X)
    print("  [%s] copy accuracy %5.1f%%   mean alpha on the answer position %.3f" % (tag, acc, np.mean(alpha_on_answer)))
    return acc, float(np.mean(alpha_on_answer))


print("\nbefore training:")
evaluate(Xta, Yta, Pta, "taught")
evaluate(Xhe, Yhe, Phe, "held-out")

hist = []
for step in range(1, a.steps + 1):
    idx = rng.integers(0, len(Xtr), size=a.batch)
    logits, _ = forward(Xtr[idx])
    loss = T.softmax_ce(logits, Ytr[idx])
    for p in params:
        p.zero_grad()
    loss.backward()
    for p in params:
        p.data = p.data - a.lr * p.grad
    if step % 100 == 0:
        print("  step %5d/%d loss %7.4f" % (step, a.steps, float(loss.data)), flush=True)
    if step % 500 == 0 or step == a.steps:
        ta, ata = evaluate(Xta, Yta, Pta, "taught")
        he, ahe = evaluate(Xhe, Yhe, Phe, "held-out")
        hist.append(dict(step=step, taught=ta, held=he, alpha_taught=ata, alpha_held=ahe))

ft, fh = hist[-1]["taught"], hist[-1]["held"]
print()
print("C1 taught >= 60%%  : %.1f%% -> %s   (no-pointer arm: 17.5%%)" % (ft, "PASS" if ft >= 60 else "FAIL"))
print("C2 held-out >= 30%%: %.1f%% -> %s   (no-pointer arm: 0.0%%)" % (fh, "PASS" if fh >= 30 else "FAIL"))
print("C3 alpha on answer > 0.5: %.3f (held-out %.3f) -> %s"
      % (hist[-1]["alpha_taught"], hist[-1]["alpha_held"],
         "PASS" if hist[-1]["alpha_taught"] > 0.5 else "FAIL"))
json.dump(dict(hist=hist, d=D, window=W, steps=a.steps, lr=a.lr), open(HERE + "/lens/runs/COPY-POINTER.json", "w"),
          indent=1)
print("wrote %s/lens/runs/COPY-POINTER.json" % HERE)
