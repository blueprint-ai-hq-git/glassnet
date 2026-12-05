"""Is the copy operation destroyed, or only its readout matrix?

Facts already measured: the pointer's AIM survives mixed training (0.66-0.77 of the position mass on the right slot,
chance 0.031), and yet copying falls to single digits. The pointer in the chat model computes

    logits = (alpha-weighted window embedding) @ ptrW @ E^T

`ptrW` is a learned 512x512 that language batches keep pushing. If that matrix is what dies, then replacing it with the
IDENTITY gives a copy route with no parameters to overwrite: the answer becomes literally "output the token at the
attended position", because (alpha-weighted embedding) @ E^T is the attention-weighted sum of one-hot token scores.

PREDICTION, recorded before measuring: on a language-trained checkpoint with copying already destroyed, the identity
readout restores copy accuracy to at least half of the aim mass (aim 0.6-0.7 -> copy 30-50%), with no training at all.

Usage: python3 tools/identity_pointer_eval.py <checkpoint.npz> [...]
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "lens", "scripts"))
os.environ.setdefault("CHAT_DATA_DIR", os.path.join(HERE, "data", "chat", "prepared_mix_ctrl_honest"))

import lens.tensor as T
from lens import api

z = np.load(os.path.join(HERE, "lens", "runs", "copy_items.npz"))
ITEMS = {"taught": (z["Xta"], z["Yta"], z["Pta"]), "held": (z["Xhe"], z["Yhe"], z["Phe"])}


def run(net, X, Y, POS):
    V = net.V
    table = getattr(net, "pemb", None)
    E = np.asarray(T.backend.to_cpu((table if table is not None else net.emb).data), dtype=np.float32)
    acc_asm = acc_ptr = acc_id = acc_id_aim = 0
    aim_mass = []
    for i in range(0, len(X), 150):
        xb, yb, pb = X[i:i + 150], Y[i:i + 150], POS[i:i + 150]
        out = net.forward(xb)
        keep = getattr(net, "pointer_only", False)
        net.pointer_only = False
        full = np.asarray(T.backend.to_cpu(net.forward(xb)["logits"].data), dtype=np.float64)[:, :V]
        net.pointer_only = True
        ptr = np.asarray(T.backend.to_cpu(net.forward(xb)["logits"].data), dtype=np.float64)[:, :V]
        net.pointer_only = keep
        alpha = np.asarray(T.backend.to_cpu(out["pointer_alpha"].data), dtype=np.float64)
        acc_asm += int((full.argmax(axis=1) == yb).sum())
        acc_ptr += int((ptr.argmax(axis=1) == yb).sum())
        # identity readout: alpha-weighted average of the window's embedding rows, then tied to the same table
        for r in range(len(xb)):
            vec = alpha[r] @ E[xb[r]]                      # (D,)
            lg = E @ vec                                   # (V,) cosine-free dot product, tied to embeddings
            if int(lg.argmax()) == int(yb[r]):
                acc_id += 1
        aim_mass.append(alpha[np.arange(len(yb)), pb])
    n = len(X)
    return (100.0 * acc_asm / n, 100.0 * acc_ptr / n, 100.0 * acc_id / n, float(np.mean(np.concatenate(aim_mass))))


for ck in sys.argv[1:]:
    net = api.load(ck, device="cpu")
    print("\n=== %s ===  route=%s sep_emb=%s" % (os.path.basename(ck), getattr(net, "route", None),
                                                 getattr(net, "pemb", None) is not None))
    print("  %-7s %-28s %-28s %s" % ("items", "assembled / pointer-only", "identity readout", "AIM mass"))
    for name, (X, Y, POS) in ITEMS.items():
        a, p, ident, aim = run(net, X, Y, POS)
        print("  %-7s %6.1f%% / %6.1f%%            %6.1f%%                       %.4f"
              % (name, a, p, ident, aim))
