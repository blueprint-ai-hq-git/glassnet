import json, numpy as np
D = "/run/media/yahya/HARD DISK 4/GlassNet/data/chat/prepared_mix_ctrl_honest"
vocab = json.load(open(D + "/vocab_v12000.json"))     # list: id -> word
ids = np.load(D + "/ids_v12000.npy", mmap_mode="r")
bounds = np.load(D + "/bounds_v12000.npy", mmap_mode="r")
split = np.load(D + "/split_matched_v1.npy", mmap_mode="r")
txt, nch = [], 0
for j in range(len(bounds) - 1):
    if split[j] != 1:
        continue
    seg = np.asarray(ids[bounds[j]:bounds[j + 1]])
    s = " ".join(vocab[int(t)] for t in seg if int(t) < len(vocab))
    s = " ".join(s.split())
    if len(s) < 300:
        continue
    txt.append(s)
    nch += len(s)
    if nch > 300000:
        break
open("/run/media/yahya/HARD DISK 4/GlassNet/data/models/val_text.txt", "w").write("\n".join(txt))
print("conversations", len(txt), "chars", nch)
print("first 160:", txt[0][:160] if txt else "(none)")
