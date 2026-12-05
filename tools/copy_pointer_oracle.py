"""Why can the pointer copy taught words at 94.2% but held-out words at 0.5%?

The run (lens/runs/COPY-QK.txt) learned the copy operation for the 4,852 words it was trained on and almost nothing for
the 4,853 it was not. Two very different faults produce that pattern, and they need different fixes:

  (a) it cannot say WHAT to look for on a word it has never copied  -> the MATCHING is word-specific
  (b) it can find the position but cannot PRONOUNCE the word        -> the COPY PATH (ptrW -> emb.T) is word-specific

So: hold the copy path fixed and replace the learned pointer weights with an ORACLE pointer that puts all its weight on
the answer position. Then compare.

  oracle accuracy high + learned accuracy low  -> fault (a), the matching. Fix: better matching, not a bigger readout.
  oracle accuracy low too                      -> fault (b), the copy path. Fix: the ptrW/embedding tie.

Everything is computed with the checkpoint's own weights, on the same held-out items the run was scored on.

Run: python3 tools/copy_pointer_oracle.py [checkpoint]
"""
import json
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CORPUS = HERE + "/data/chat/prepared_mix_ctrl_honest"
sys.path.insert(0, HERE)
from lens import api as L                    # noqa: E402

CK = sys.argv[1] if len(sys.argv) > 1 else HERE + "/lens/runs/chat/copy_qk_s0_final.npz"
words = json.load(open(CORPUS + "/vocab_v12000.json"))
stoi = {w: i for i, w in enumerate(words)}
TOKEN_RE = re.compile(r"[A-Za-z']+|[0-9]+|[^\sA-Za-z0-9]")

m = L.load(CK, device="cpu")
print("checkpoint %s | pointer %s | pointer_qk %s" % (CK.split("/")[-1], m.pointer, m.pointer_qk))
D, W, V = m.D, m.W, m.V
emb = np.asarray(L.backend.to_cpu(m.emb.data), dtype=np.float64)
ptrW = np.asarray(L.backend.to_cpu(m.ptrW.data), dtype=np.float64)
Wq = np.asarray(L.backend.to_cpu(m.Wq.data), dtype=np.float64) if m.pointer_qk else None
Wk = np.asarray(L.backend.to_cpu(m.Wk.data), dtype=np.float64) if m.pointer_qk else None

# rebuild exactly the items the run used (same generator and seeds as train_copy_task.py)
alpha_words = [w for w in words if re.fullmatch(r"[a-z]{4,10}", w)]
rng = np.random.default_rng(0)
rng.shuffle(alpha_words)
half = len(alpha_words) // 2
TAUGHT, HELD = alpha_words[:half], alpha_words[half:]


def make_items(ws, n, seed):
    r = np.random.default_rng(seed)
    X = np.zeros((n, W), dtype=np.int64)
    Y = np.zeros(n, dtype=np.int64)
    P = np.zeros(n, dtype=np.int64)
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
        ids = re.findall(r"[A-Za-z']+|[0-9]+|[^\sA-Za-z0-9]", prompt.lower())
        ids = ids[-W:]
        ids = [stoi.get(t, stoi["<unk>"]) for t in ids]
        X[i, W - len(ids):] = ids
        Y[i] = stoi[w]
        where = np.where(np.asarray(ids) == Y[i])[0]
        P[i] = (W - len(ids) + (where[-1] if len(where) else 0))
    return X, Y, P


def pointer_logits(X, P, mode):
    out = np.zeros((len(X), V))
    for i in range(0, len(X), 200):
        xb = X[i:i + 200]
        pb = P[i:i + 200]
        E = emb[xb]                                   # (n, W, D)
        n = len(xb)
        if mode == "learned":
            q = emb[xb[:, -1]]                        # (n, D)
            # E (n,W,D) @ Wk (D,D) -> (n,W,D); q@Wq (n,D). Match on the last axis.
            scores = np.einsum("nwd,de,ne->nw", E, Wk, q @ Wq) if Wq is not None else np.einsum("nwd,nd->nw", E, q)
            scores = scores - scores.max(axis=1, keepdims=True)
            a = np.exp(scores)
            a = a / a.sum(axis=1, keepdims=True)
        elif mode == "uniform":
            a = np.ones((n, W)) / W
        else:                                          # oracle
            a = np.zeros((n, W))
            a[np.arange(n), pb] = 1.0
        ptr = np.einsum("nw,nwd->nd", a, E)
        out[i:i + 200] = (ptr @ ptrW) @ emb.T
    return out


for tag, ws, seed in (("TAUGHT", TAUGHT, 2), ("HELD-OUT", HELD, 3)):
    X, Y, P = make_items(ws, 600, seed)
    res = {}
    on_pos = float("nan")
    for mode in ("learned", "oracle", "uniform"):
        lg = pointer_logits(X, P, mode)
        res[mode] = 100.0 * float((lg.argmax(axis=1) == Y).mean())
        # how often is the learned pointer actually ON the answer position?
        if mode == "learned":
            E = emb[X]
            q = emb[X[:, -1]]
            sc = np.einsum("nwd,de,ne->nw", E, Wk, q @ Wq) if Wq is not None else np.einsum("nwd,nd->nw", E, q)
            on_pos = 100.0 * float((sc.argmax(axis=1) == P).mean())
    print("%-9s pointer-only accuracy: learned %5.1f%% | ORACLE %5.1f%% | uniform %5.1f%% | pointer lands on the answer "
          "position %5.1f%% of the time" % (tag, res["learned"], res["oracle"], res["uniform"], on_pos))
