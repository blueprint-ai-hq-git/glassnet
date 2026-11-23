import sys
sys.path.insert(0, ".")
import numpy as np
import lens
from lens.concepts import Concept

# concepts from the vocabulary itself: word-presence concepts over frequent tokens, the project's own definition
import json
meta = json.load(open("data/chat/prepared_mix_ctrl_honest/meta_v12000.json"))
V = int(meta.get("vocab", 12002))
words = meta.get("vocab_list") or meta.get("words")
if words is None:
    ids = np.load("data/chat/prepared_mix_ctrl_honest/ids_v12000.npy", mmap_mode="r")
    head = np.asarray(ids[:200000], dtype=np.int64)
    freq = np.bincount(head, minlength=V)
    words = [int(w) for w in np.argsort(-freq)[:64]]
concepts = [Concept("w%d" % i, [int(w)]) for i, w in enumerate(words[:24])]
print("concepts:", len(concepts))

for dev in ("gpu", "cpu"):
    try:
        net = lens.Net(vocab=V, concepts=concepts, d=128, window=32, device=dev, seed=0)
        params = sum(p.data.size for p in net.parameters())
        print("device %-4s OK | %s params" % (dev, format(params, ",")))
        if dev == "gpu":
            lens.save(net, "lens/runs/chat/ship_gpu_d128.npz")
            print("saved lens/runs/chat/ship_gpu_d128.npz")
            break
    except Exception as e:
        print("device %-4s FAILED: %s: %s" % (dev, type(e).__name__, str(e)[:200]))
