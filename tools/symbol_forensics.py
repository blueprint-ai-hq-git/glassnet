"""Where does the punctuation loop come from? The model is open, so this is answerable.

PREDICTION, written before measuring (2026-11-10):
  The loop will come mostly from the COPY path (`dmix` -> tied embedding readout), not from the concept layer.
  Reason: the window already contains the repeated symbol, and the tied readout lets the model echo a token from
  the window cheaply, so once `*` appears the copy path keeps re-supplying it. If that is wrong and the concept
  path carries the symbol mass, the prediction is falsified and the cause is in the 36 readable concepts.

The model has two logit paths, and they can be separated exactly:
    concept path : logits_c = sigmoid(concept(x)) @ answer.W + answer.b      (36 readable numbers)
    copy path    : logits_d = relu(x @ dmix) @ emb^T                        (position-aware echo)
    total        : logits   = logits_c + logits_d

So each symbol prediction can be attributed to readable concepts or to echoing, with no approximation.
"""
import json, re, sys
import numpy as np
sys.path.insert(0, "/run/media/yahya/HARD DISK 4/GlassNet")
from lens import api as L

W = "/run/media/yahya/HARD DISK 4/GlassNet/data/chat/prepared_mix_ctrl_honest"
words = json.load(open(W + "/vocab_v12000.json"))
ISSYM = np.array([bool(w) and not any(c.isalnum() for c in w) for w in words])
stoi = {w: i for i, w in enumerate(words)}
UNK = words.index("<unk>")
m = L.load("/run/media/yahya/HARD DISK 4/GlassNet/lens/runs/chat/gpu_d512_s0_best.npz", device="cpu")
AW = np.asarray(m.answer.W.data if hasattr(m.answer, "W") else m.answer["W"], dtype=np.float64)
AW = AW.reshape(36, -1)
AB = np.asarray(getattr(m.answer, "b").data, dtype=np.float64).reshape(-1)
E = np.asarray(m.emb.data if hasattr(m.emb, "data") else m.emb, dtype=np.float64).reshape(len(words), -1)
DM = np.asarray(m.dmix.data if hasattr(m.dmix, "data") else m.dmix, dtype=np.float64)
K = AW.shape[0]


def paths(ids):
    win = np.asarray(ids[-m.W:], dtype=np.int64)
    win = np.concatenate([np.zeros(m.W - len(win), dtype=np.int64), win])
    res = m.forward(win[None, :])
    h = np.asarray(res["concepts"].data, dtype=np.float64).reshape(-1)
    # both paths take the FLATTENED window: concept.W and dmix are (W*D, .) - measured, not assumed
    x = np.asarray(res["window_input"].data, dtype=np.float64).reshape(-1)
    lc = h @ AW + AB
    ld = np.maximum(x @ DM, 0.0) @ E.T
    return h, lc, ld, lc + ld


def p_of(lg):
    lg = lg.copy(); lg[UNK] = -1e9
    z = np.exp(lg - lg.max()); return z / z.sum()


PROMPTS = ["hello , how are you ?", "the capital of france is", "the sea is"]
print("PREDICTION (recorded before measuring): the loop comes mostly from the copy path, not the concepts.")
print()
print("%-3s %-9s %-6s %8s %8s %8s   %-10s %-10s" %
      ("st", "token", "sym?", "p(sym)", "concept", "copy", "top1 total", "top1 copy"))
for q in PROMPTS:
    ids = [stoi.get(t, UNK) for t in re.findall(r"[A-Za-z']+|[0-9]+|[^\sA-Za-z0-9]", q.lower())]
    print("\n  prompt: %s" % q)
    for step in range(14):
        h, lc, ld, lt = paths(ids)
        pc, pd, pt = p_of(lc), p_of(ld), p_of(lt)
        nxt = int(np.argmax(pt))
        print("%-3d %-9s %-6s %7.3f %8.3f %8.3f   %-10s %-10s"
              % (step, repr(words[nxt])[:9], "SYM" if ISSYM[nxt] else "-",
                 pt[ISSYM].sum(), pc[ISSYM].sum(), pd[ISSYM].sum(),
                 repr(words[int(np.argmax(pt))])[:9], repr(words[int(np.argmax(pd))])[:9]))
        ids.append(nxt)

print("\n=== which readable concepts vote for the top symbol tokens ===")
top_syms = [i for i in np.argsort(-np.bincount(np.asarray([i for i in range(len(words))], dtype=np.int64))) if ISSYM[i]][:6]
for i, tok in enumerate(sorted([i for i in range(len(words)) if ISSYM[i]],
                               key=lambda i: -AW[:, i].max())[:6]):
    col = AW[:, tok]
    order = np.argsort(-col)[:4]
    print("  %-5s strongest concepts: %s" % (repr(words[tok]),
          "  ".join("c%d %.2f" % (k, col[k]) for k in order)))

print("\n=== what each concept votes for (its top 6 tokens) ===")
for k in range(K):
    top = np.argsort(-AW[k])[:6]
    symshare = float(AW[k][ISSYM].sum() / (np.abs(AW[k]).sum() + 1e-9))
    print("  c%-2d symbol-weight %.0f%%  %s" % (k, 100 * symshare, " ".join(repr(words[j])[:7] for j in top)))
