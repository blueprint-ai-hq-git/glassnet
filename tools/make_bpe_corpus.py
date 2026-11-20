"""Decode a slice of the TRAIN split to plain text so our own BPE can be trained on it.

Why decode rather than reuse val_text: the tokeniser must be trained on data the evaluation never sees, and the split is already built.
"""
import json, numpy as np
P = "/run/media/yahya/HARD DISK 4/GlassNet"
D = P + "/data/chat/prepared_mix_ctrl_honest"
vocab = json.load(open(D + "/vocab_v12000.json"))
ids = np.load(D + "/ids_v12000.npy", mmap_mode="r")
bounds = np.load(D + "/bounds_v12000.npy", mmap_mode="r")
split = np.load(D + "/split_matched_v1.npy", mmap_mode="r")
out, nch = [], 0
for j in range(len(bounds) - 1):
    if split[j] != 0:                      # TRAIN only
        continue
    seg = np.asarray(ids[bounds[j]:bounds[j + 1]])
    s = " ".join(vocab[int(t)] for t in seg if int(t) < len(vocab))
    out.append(" ".join(s.split()))
    nch += len(s)
    if nch > 3_000_000:
        break
open(P + "/data/models/bpe_train.txt", "w").write("\n".join(out))
print("conversations", len(out), "chars", nch)
