"""What would it cost to let the 36 concepts make the decision?

The readable path explains only 7.3% of this model's choices (docs/READABLE-PATH-EXPLAINS-7PCT.md), so the
architecture has a choice: give the concepts the decision and pay the accuracy, or keep them as an honest monitor.
This measures the price, using the same matched validation windows for every arm:

  full          = concept path + copy path   (what the model does now)
  concept only  = the answer a person could read off the 36 named numbers
  copy only     = the echo path on its own

All three are scored in the SAME harness against the same targets, so the comparison is internally consistent.
The absolute figure will not equal the trainer's 25.52% because that counts assistant-only target positions with a
different window convention; `full` in this file is the reference for the other two.
"""
import json, os, sys
import numpy as np

# THE CORPUS MUST BE NAMED, NOT INHERITED. chat_data.build() defaults to data/chat/prepared (13,318,447 tokens,
# 86,360 conversations) while the models and the matched split live in prepared_mix_ctrl_honest (294,225,090
# tokens, 740,665 conversations). The first version of this file silently indexed a 740,665-entry split into the
# 86,360-conversation corpus and printed 3.00% - a wrong-corpus number that looked like a result. Guard, do not
# trust: the environment is set here and the shapes are asserted below.
os.environ["CHAT_DATA_DIR"] = "/run/media/yahya/HARD DISK 4/GlassNet/data/chat/prepared_mix_ctrl_honest"
sys.path.insert(0, "/run/media/yahya/HARD DISK 4/GlassNet")
sys.path.insert(0, "/run/media/yahya/HARD DISK 4/GlassNet/lens/scripts")
from lens import api as L
import chat_data

W = "/run/media/yahya/HARD DISK 4/GlassNet/data/chat/prepared_mix_ctrl_honest"
ck = sys.argv[1] if len(sys.argv) > 1 else "/run/media/yahya/HARD DISK 4/GlassNet/lens/runs/chat/matched_d512_s0_best.npz"
N = int(sys.argv[2]) if len(sys.argv) > 2 else 600
m = L.load(ck, device="cpu")
d = chat_data.build()
ids, vocab, bounds = d["ids"], d["vocab"], d["bounds"]
split = np.load(W + "/split_matched_v1.npy")
assert np.asarray(split).shape[0] == len(bounds) - 1, (
    "split has %d conversations, corpus has %d - refusing to score a mismatched split"
    % (np.asarray(split).shape[0], len(bounds) - 1))
assert m.V == len(vocab), "checkpoint vocabulary %d != corpus vocabulary %d" % (m.V, len(vocab))
Xv, Yv, _ = chat_data.make_windows(ids, bounds, split, m.W, which=1, return_index=True,
                                   max_windows=N, seed=7)
AW = np.asarray(m.answer.W.data, dtype=np.float64)
AB = np.asarray(m.answer.b.data, dtype=np.float64).reshape(-1)
E = np.asarray(m.emb.data, dtype=np.float64)
DM = np.asarray(m.dmix.data, dtype=np.float64)
UNK = vocab.index("<unk>")
Xtr = np.asarray(Xv, dtype=np.int64)
Ytr = np.asarray(Yv, dtype=np.int64)

hit = {"full": 0, "concept": 0, "copy": 0, "agree": 0}
n = 0
for i in range(0, len(Xtr), 100):
    xb = Xtr[i:i + 100]
    yb = Ytr[i:i + 100]
    out = m.forward(xb)
    h = np.asarray(out["concepts"].data, dtype=np.float64)
    lc = h @ AW + AB
    xf = np.asarray(out["window_input"].data, dtype=np.float64).reshape(len(xb), -1)
    ld = np.maximum(xf @ DM, 0.0) @ E.T
    lc[:, UNK] = -1e9; ld[:, UNK] = -1e9
    pf, pc, pd = np.argmax(lc + ld, 1), np.argmax(lc, 1), np.argmax(ld, 1)
    hit["full"] += int((pf == yb).sum()); hit["concept"] += int((pc == yb).sum())
    hit["copy"] += int((pd == yb).sum()); hit["agree"] += int((pc == pf).sum())
    n += len(xb)

print("checkpoint %s | %d matched validation windows | vocabulary %d" % (ck.split("/")[-1], n, len(vocab)))
print("(the trainer's 25.52%% counts assistant-only positions with its own window convention, so `full` below is the")
print(" reference for the other two arms, not a replacement for that number)")
print()
for k in ("full", "concept", "copy"):
    print("  %-13s %6.2f%%" % (k, 100.0 * hit[k] / n))
print("  concept path agrees with the full model: %.1f%%" % (100.0 * hit["agree"] / n))
print()
cost = 100.0 * (hit["full"] - hit["concept"]) / n
print("PRICE OF MAKING THE CONCEPTS DECIDE: %.2f pp of accuracy (%.2f%% -> %.2f%%)"
      % (cost, 100.0 * hit["full"] / n, 100.0 * hit["concept"] / n))
