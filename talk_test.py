"""DOES IT TALK? Greedy decode through the model's own forward pass. Print what it says, no spin."""
import os, sys
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path[:] = [p for p in sys.path if os.path.abspath(p or ".") != os.path.join(ROOT, "lens")]
sys.path.insert(0, ROOT)
os.chdir(ROOT)
import json
import numpy as np
import lens
from lens.model import forward_arrays

ship = sys.argv[1] if len(sys.argv) > 1 else "lens/runs/chat/ship_gpu_d128.npz"
net = lens.load(ship, device="cpu")
print("model:", ship)
ids_src = np.load("data/chat/prepared_mix_ctrl_honest/ids_v12000.npy", mmap_mode="r")
prompt = [int(x) for x in np.asarray(ids_src[:16])]
ctx = list(prompt)
outs = []
for _ in range(20):
    try:
        arrs = forward_arrays(net, np.array([ctx[-net.window:]], dtype=np.int64))
        lg = arrs[-1] if not isinstance(arrs, dict) else arrs.get("logits", arrs)
        lg = np.asarray(getattr(lg, "data", lg))
        nxt = int(np.argmax(lg.reshape(-1, lg.shape[-1])[-1]))
    except Exception as e:
        print("forward failed: %s: %s" % (type(e).__name__, str(e)[:200]))
        break
    outs.append(nxt)
    ctx.append(nxt)
print("prompt token ids :", prompt[:16])
print("generated ids    :", outs)
print()
print("VERDICT: these ids are what the model chose. If they do not form words, it cannot talk yet.")
