"""Can an INFERENCE-TIME switch give back the copy ability that training destroys?

Six training schedules failed to hold copying and language at once (docs/TWO-STAGE-FAILS.md, docs/COPY-PEAK.md). But
docs/POINTER-AIM-VS-VOTE.md measured that the pointer never loses its AIM: it still puts 0.66-0.77 of its position mass on
the right slot after mixed training. So the question this tool asks is different: forget training, just DECIDE at
inference. If the pointer is sharp, take its answer; otherwise take the language answer. Nothing in the gradient can
overwrite a decision that is made outside it.

PREDICTION, recorded before measuring: on langfirst_stage1_final (language 26.82%, copying destroyed by language-only
training) a hard switch at a high sharpness threshold restores held-out copying to 40% or better while costing language
less than 1.5 points, because the switch only fires on windows where the pointer is confident.

Usage: python3 tools/hard_route_eval.py <checkpoint.npz> [more checkpoints]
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
import chat_data as cd

W = 32


def language_items(n=500, seed=11):
    """Real corpus windows from the held-out conversations, the same builder the trainer uses."""
    d = cd.build()
    split = np.asarray(np.load(os.path.join(os.environ["CHAT_DATA_DIR"], "split_matched_v1.npy")))
    if len(split) != len(d["bounds"]) - 1:
        raise SystemExit("split/corpus mismatch, refusing")
    X, y = cd.make_windows(d["ids"], d["bounds"], split, W, which=1, max_windows=n, seed=seed)
    return np.asarray(X, dtype=np.int64), np.asarray(y, dtype=np.int64)


def evaluate(net, X, y, thr):
    """Accuracy with the hard switch: pointer's answer when its sharpness passes thr, otherwise the language answer."""
    hit_full = hit_switch = nptr = 0
    for i in range(0, len(X), 150):
        xb, yb = X[i:i + 150], y[i:i + 150]
        out = net.forward(xb)
        full = np.asarray(T.backend.to_cpu(out["logits"].data), dtype=np.float64)[:, :net.V]
        amax = np.asarray(T.backend.to_cpu(out["pointer_alpha"].data), dtype=np.float64).max(axis=1)
        keep = getattr(net, "pointer_only", False)
        net.pointer_only = True
        pl = np.asarray(T.backend.to_cpu(net.forward(xb)["logits"].data), dtype=np.float64)[:, :net.V]
        net.pointer_only = keep
        switch = amax >= thr
        nptr += int(switch.sum())
        pred = np.where(switch, pl.argmax(axis=1), full.argmax(axis=1))
        hit_full += int((full.argmax(axis=1) == yb).sum())
        hit_switch += int((pred == yb).sum())
    n = len(X)
    return 100.0 * hit_full / n, 100.0 * hit_switch / n, 100.0 * nptr / n


def main(ckpts):
    z = np.load(os.path.join(HERE, "lens", "runs", "copy_items.npz"))
    Xta, Yta = z["Xta"], z["Yta"]
    Xhe, Yhe = z["Xhe"], z["Yhe"]
    Xl, yl = language_items()
    print("items: %d taught / %d held-out copy, %d language windows" % (len(Xta), len(Xhe), len(Xl)))
    for ck in ckpts:
        net = api.load(ck, device="cpu")
        print("\n=== %s ===" % os.path.basename(ck))
        base_ta, _, _ = evaluate(net, Xta, Yta, 2.0)          # threshold above 1: switch never fires
        base_he, _, _ = evaluate(net, Xhe, Yhe, 2.0)
        base_l, _, base_fire = evaluate(net, Xl, yl, 2.0)
        print("no switch      : taught %5.1f%%  held-out %5.1f%%  language %5.2f%%" % (base_ta, base_he, base_l))
        print("  threshold   taught     held-out    language   fired")
        for thr in (0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50):
            ta, _, fta = evaluate(net, Xta, Yta, thr)
            he, _, fhe = evaluate(net, Xhe, Yhe, thr)
            l, _, fl = evaluate(net, Xl, yl, thr)
            print("  %.2f        %5.1f%%     %5.1f%%      %5.2f%%     %4.1f%% copy / %4.1f%% language"
                  % (thr, ta, he, l, fta, fl))


if __name__ == "__main__":
    main(sys.argv[1:])
