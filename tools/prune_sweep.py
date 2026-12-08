#!/usr/bin/env python3
"""DEAD-WIRE PRUNE SWEEP - does removing near-zero wires fix loud-but-silent concepts, and what does it cost?

WHY. tools/audit_activation_vs_contribution.py measured a misleading rate of 0.48% on the dense 42-wire model
against 18.1% / 12.0% / 24.2% on the sparser arms. My first explanation for that ("the budget was trained in")
was tested and withdrawn; the surviving explanation is that the sparse arms carry DEAD wires - wired, but with
a weight near zero for the word they supposedly feed - and a reader who sees activation 0.99 on a dead wire is
being lied to. If that explanation is right, pruning the near-zero wires should collapse the misleading rate at
almost no accuracy cost.

This runs the same audit loop as the audit tool, on the same held-out windows, over a ladder of mass thresholds
from lens/mass_wiring.py. The untrimmed model is measured inside the same process, so the comparison is paired
and no cross-run variance can explain a difference.

Pre-registration: lens/runs/PREREG-DEADWIRE-PRUNE.md, written before this file was run.
PASS = misleading rate < 6.00% and accuracy within 1.00 point of the untrimmed baseline, at some single setting.
"""
import argparse, json, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "lens"), os.path.join(ROOT, "lens", "scripts")]
DATA = os.path.join(ROOT, "data", "chat", "prepared_bpe")
LOUD = 0.90          # same as the audit tool: a concept counts as loud at activation >= 0.90
SAY = 0.01           # same as the audit tool: silent when its share is < 1% of the word's top contribution


def audit(net, A, X, Y):
    """Accuracy and misleading rate for one answer-layer weight matrix A, on the given windows."""
    n_loud = n_mis = 0
    acc = [0, 0]
    for i in range(0, len(X), 128):
        out = net.forward_arrays(X[i:i + 128])
        C = np.asarray(out["concepts"]); L = np.asarray(out["logits"])
        if C.ndim == 3:
            C = C[:, -1, :]
        if L.ndim == 3:
            L = L[:, -1, :]
        pred = L.argmax(axis=1)
        acc[0] += int((pred == Y[i:i + 128]).sum()); acc[1] += len(pred)
        for b in range(C.shape[0]):
            cb = C[b].astype(np.float64)
            contrib = np.abs(cb * A[:, pred[b]])
            big = contrib.max() if contrib.size else 0.0
            loud = cb >= LOUD
            silent = contrib < SAY * big if big > 0 else np.ones_like(loud)
            n_loud += int(loud.sum())
            n_mis += int((loud & silent).sum())
    return acc[0] / max(acc[1], 1), (n_mis / n_loud if n_loud else None), n_loud, n_mis


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="lens/runs/chat/ours30wide_s0_best.npz")
    ap.add_argument("--windows", type=int, default=500)
    ap.add_argument("--json", default="lens/runs/DEADWIRE-PRUNE-SWEEP.json")
    a = ap.parse_args()
    import lens
    from mass_wiring import project
    net = lens.load(a.ckpt if os.path.isabs(a.ckpt) else os.path.join(ROOT, a.ckpt), device="cpu")
    W = int(net.W)
    ids = np.asarray(np.load(os.path.join(DATA, "ids_v12000.npy"), mmap_mode="r"))
    bounds = np.load(os.path.join(DATA, "bounds_v12000.npy")); split = np.load(os.path.join(DATA, "split_v12000.npy"))
    X, Y = __import__("chat_data").make_windows(ids, bounds, split, W, which=1, max_windows=a.windows)
    X = np.asarray(X); Y = np.asarray(Y)

    A_orig = np.array(np.asarray(net.answer.W.data, dtype=np.float64), copy=True)
    base_acc, base_mis, base_loud, base_misn = audit(net, A_orig, X, Y)
    print("untrimmed baseline: acc %.4f  misleading %.2f%%  (%d of %d loud slots)"
          % (base_acc, 100 * base_mis, base_misn, base_loud))

    rows = [{"mass": None, "wires_median": int(A_orig.shape[0]), "wires_p90": int(A_orig.shape[0]),
             "accuracy": base_acc, "misleading_rate": base_mis, "loud": base_loud, "misleading": base_misn}]
    for mass in (0.90, 0.95, 0.98, 0.99, 1.00):
        Ap, counts = project(A_orig, mass=mass)
        net.answer.W.data = Ap.astype(np.float32)
        acc, mis, loud, misn = audit(net, Ap, X, Y)
        d = 100 * (acc - base_acc)
        rows.append({"mass": mass, "wires_median": int(np.median(counts)), "wires_p90": int(np.percentile(counts, 90)),
                     "accuracy": acc, "accuracy_delta_pts": d, "misleading_rate": mis,
                     "loud": loud, "misleading": misn,
                     "passes_bar": bool(mis is not None and mis < 0.06 and d >= -1.00)})
        print("mass %.2f: wires %2d (p90 %2d)  acc %.4f (%+.2f pts)  misleading %5.2f%%  -> %s"
              % (mass, np.median(counts), np.percentile(counts, 90), acc, d, 100 * mis,
                 "PASS" if rows[-1]["passes_bar"] else "fails"))

    net.answer.W.data = A_orig.astype(np.float32)   # leave the checkpoint object untouched
    json.dump({"checkpoint": a.ckpt, "windows": int(len(X)),
               "bar": {"misleading_below": 0.06, "accuracy_within_pts": 1.00}, "rows": rows},
              open(os.path.join(ROOT, a.json), "w"), indent=1)
    print("\nwrote", a.json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
