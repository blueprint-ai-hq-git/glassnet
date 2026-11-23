"""Build a GPU ship for the long-context trainer. MUST live at the project root: if this file were inside lens/, then `import cuda`
would resolve to our own lens/cuda/ package and cupy 14.2 dies with ModuleNotFoundError: No module named 'cuda.pathfinder'
(the bug documented in lens/stream_train.py, which cost a whole session on 2026-10-20)."""
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path[:] = [p for p in sys.path if os.path.abspath(p or ".") != os.path.join(ROOT, "lens")]
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import json

import numpy as np

import lens
from lens.concepts import Concept

meta = json.load(open("data/chat/prepared_mix_ctrl_honest/meta_v12000.json"))
V = int(meta.get("vocab", 12002))
ids = np.load("data/chat/prepared_mix_ctrl_honest/ids_v12000.npy", mmap_mode="r")
head = np.asarray(ids[:300000], dtype=np.int64)
freq = np.bincount(head, minlength=V)
top = [int(w) for w in np.argsort(-freq)[:24]]
concepts = [Concept("w%d" % i, [w]) for i, w in enumerate(top)]
print("vocabulary %s | concepts %d (one per frequent token)" % (format(V, ","), len(concepts)))

try:
    net = lens.Net(vocab=V, concepts=concepts, d=128, window=32, device="gpu", seed=0)
    params = sum(p.data.size for p in net.parameters())
    print("device GPU OK | %s params" % format(params, ","))
    lens.save(net, "lens/runs/chat/ship_gpu_d128.npz")
    print("saved lens/runs/chat/ship_gpu_d128.npz")
except Exception as e:
    print("device GPU FAILED: %s: %s" % (type(e).__name__, str(e)[:250]))
    net = lens.Net(vocab=V, concepts=concepts, d=128, window=32, device="cpu", seed=0)
    print("device CPU OK | %s params (fallback saved)" % format(sum(p.data.size for p in net.parameters()), ","))
    lens.save(net, "lens/runs/chat/ship_cpu_d128.npz")
