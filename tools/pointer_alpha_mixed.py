"""Which half fails in a mixed model: the pointer's aim, or its vote?

LOOK INSIDE FIRST. Six mixing variants all lost most of the pointer's held-out copying (58.0% alone, 0.2-16.5% mixed)
and none of them told us WHERE the loss happened. This tool separates the two possibilities by measuring, on identical
copy items, in one checkpoint:

  AIM   does the pointer still put its probability mass on the window position that holds the word to copy?
  VOTE  how much logit magnitude does the pointer's output actually carry, against the other pathway's?

PREDICTION, recorded before the first measurement: the pointer's AIM will survive mixing (mass on the answer position
stays high, so the operation is not eroded) and the loss will be in the VOTE (its logits are smaller in magnitude than
the competing pathway's, so its answer never wins). If AIM is what collapses instead, the mixing is destroying the
operation itself and every gate idea is beside the point.

Usage: python3 tools/pointer_alpha_mixed.py <checkpoint.npz> [...]
"""
import sys, os, json
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "lens", "scripts"))
os.environ.setdefault("CHAT_DATA_DIR", os.path.join(HERE, "data", "chat", "prepared_mix_ctrl_honest"))

import lens.tensor as T
from lens import api

def items(kind, n, seed):
    """Same copy items train_copy_task builds: a window whose last token is the cue, and the answer is a token that
    appears somewhere inside the window. 'held' words are never seen during training."""
    rng = np.random.default_rng(seed)
    r = np.random.default_rng(7)
    taught = list(range(200, 1200))
    held = list(range(1500, 2600))
    pool = taught if kind == "taught" else held
    X, Y, POS = [], [], []
    for _ in range(n):
        toks = [int(t) for t in r.choice(pool, size=K, replace=False)]
        pos = int(r.integers(0, K))       # never the last slot: that one becomes the cue
        ans = toks[pos]
        toks[-1] = 7                      # cue token, never the answer
        X.append(toks); Y.append(ans); POS.append(pos)
    return np.asarray(X, dtype=np.int64), np.asarray(Y, dtype=np.int64), np.asarray(POS)


def measure(ckpt, Xta, Yta, Pta, Xhe, Yhe, Phe):
    net = api.load(ckpt)
    print("\n=== %s ===" % os.path.basename(ckpt))
    print("pointer=%s pointer_qk=%s amp_gate=%s own_emb=%s"
          % (getattr(net, "pointer", False), getattr(net, "pointer_qk", False),
             getattr(net, "amp_gate", False), getattr(net, "pemb", None) is not None))

    def run(X, Y, POS, label):
        N = len(X)
        mass, acc_full, acc_ptr, m_full, m_ptr = [], 0, 0, [], []
        keep = getattr(net, "pointer_only", False)
        for i in range(0, N, 100):
            xb = X[i:i + 100]; yb = Y[i:i + 100]; pb = POS[i:i + 100]
            net.pointer_only = False
            out = net.forward(xb)
            lg = np.asarray(T.backend.to_cpu(out["logits"].data), dtype=np.float64)[:, :net.V]
            acc_full += int((lg.argmax(axis=1) == yb).sum())
            m_full.append(float(np.abs(lg).mean()))
            a = np.asarray(T.backend.to_cpu(out["pointer_alpha"].data), dtype=np.float64)
            mass.append(a[np.arange(len(yb)), pb])
            net.pointer_only = True
            lp = np.asarray(T.backend.to_cpu(net.forward(xb)["logits"].data), dtype=np.float64)[:, :net.V]
            acc_ptr += int((lp.argmax(axis=1) == yb).sum())
            m_ptr.append(float(np.abs(lp).mean()))
        net.pointer_only = keep
        am = float(np.mean(np.concatenate(mass)))
        print("  %-6s AIM  mass on answer position %.4f  (uniform chance %.4f)"
              % (label, am, 1.0 / K))
        print("  %-6s VOTE assembled %.1f%%   pointer alone %.1f%%   |logit| assembled %.3f vs pointer-only %.3f"
              % (label, 100.0 * acc_full / N, 100.0 * acc_ptr / N, float(np.mean(m_full)), float(np.mean(m_ptr))))
        return am, 100.0 * acc_full / N, 100.0 * acc_ptr / N

    run(Xta, Yta, Pta, "taught")
    run(Xhe, Yhe, Phe, "held")


if __name__ == "__main__":
    K = 32
    z = np.load(os.path.join(HERE, "lens", "runs", "copy_items.npz"))
    Xta, Yta, Pta = z["Xta"], z["Yta"], z["Pta"]
    Xhe, Yhe, Phe = z["Xhe"], z["Yhe"], z["Phe"]
    print("using the trainer's own %d taught / %d held-out items (dumped by --dump-items)" % (len(Xta), len(Xhe)))
    for c in sys.argv[1:]:
        try:
            measure(c, Xta, Yta, Pta, Xhe, Yhe, Phe)
        except Exception as e:
            import traceback; traceback.print_exc()
            print("FAILED on %s: %s: %s" % (c, type(e).__name__, e))
