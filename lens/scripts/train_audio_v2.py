#!/usr/bin/env python3
"""train_audio_v2.py - audio 2 -> 9 concepts (owner's money-plan step 2, ONE seed).

WHY v2: train_audio.py is gone (verify_audio.py still imports it - known rot), and the cache holds only
the 2 label-honest concepts (is_silence, has_voiced) after the 2026-12-05 audit dropped 4 fakes
(emphasis, fast_speech, is_lecture, is_casual - their labels could not be honest from a spectrogram of
the same voice on the same mic).

THE RULES THIS SCRIPT OBEYS:
  - labels are WINDOW-LOCAL and computable from the spectrogram alone (median split, threshold fitted on
    TRAIN windows only - the same protocol as the video line). No file names, no class concepts: the
    corpus is all one voice, so is_lecture-style labels are banned here BEFORE trying them.
  - every new concept must pass the strict audit: own-AUROC >= 0.65 AND own-|corr| beats best-other-|corr|
    by >= 0.1, else it is dropped exactly like the four before it. No forcing.

Usage: python3 lens/scripts/train_audio_v2.py
"""
import json
import os
import sys

import numpy as np

PROJ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJ)
sys.path.insert(0, os.path.join(PROJ, "lens", "scripts"))

from lens import tensor as T       # noqa: E402
from lens import backend as B      # noqa: E402
from lens.audio import AudioNet, save  # noqa: E402
from lens.chat import train_xray  # noqa: E402   the Training X-Ray hook (owner rule: not just a loss number)

CACHE = os.path.join(PROJ, "data", "audio", "audio_v1.npz")
META = os.path.join(PROJ, "data", "audio", "audio_v1_meta.json")
OUT = os.path.join(PROJ, "lens", "runs", "audio")
SEED = 0
EPOCHS = int(os.environ.get("AUDIO_EPOCHS", "20"))
BATCH = 128
LR = 0.2
BAR = 0.65          # own-AUROC bar (same number the video line uses)
GAP = 0.10          # own-corr must beat best-other-corr by this much

# window-local measures on the dB spectrogram X (N, W=50 cols, F=65 bins, bin k = k*62.5 Hz, 0..4 kHz)
def m_high_band(X):
    return X[:, :, 48:].mean(axis=(1, 2))                       # 3-4 kHz content


def m_broadband(X):
    return X.mean(axis=1).std(axis=1)                           # LOW std = flat spectrum (noise-like)


def m_tonal_peak(X):
    s = X.mean(axis=1)                                          # (N, F) time-mean spectrum
    return s.max(axis=1) - s.mean(axis=1)                       # peakiness


def m_energy_rise(X):
    e = X.mean(axis=2)                                          # (N, W) column energy
    t = (np.arange(e.shape[1], dtype=np.float32) - e.shape[1] / 2.0)
    return (e * t).mean(axis=1)                                 # slope proxy (centered t: pure slope)


def m_onset(X):
    e = X.mean(axis=2)
    return e[:, 0] - e.mean(axis=1)                             # attack at window start


def m_dynamic_range(X):
    e = X.mean(axis=2)
    return e.max(axis=1) - e.min(axis=1)                        # loud-to-quiet span in the window


def m_mid_band(X):
    return X[:, :, 33:48].mean(axis=(1, 2))                     # 2-3 kHz content


CANDIDATES = [  # (name, measure, direction, formula text) - directions fixed a priori, NOT chosen by test
    ("has_high_band", m_high_band, +1, "mean dB of bins 48..64 (3-4 kHz) > train-median"),
    ("is_broadband", m_broadband, -1, "std across bins of time-mean dB < train-median (flat spectrum)"),
    ("has_tonal_peak", m_tonal_peak, +1, "(max bin - mean bin) of time-mean dB > train-median"),
    ("has_energy_rise", m_energy_rise, +1, "column-energy slope over the window > train-median"),
    ("has_onset", m_onset, +1, "(first column energy - mean column energy) > train-median"),
    ("has_dynamic_range", m_dynamic_range, +1, "(max column energy - min) > train-median"),
    ("has_mid_band", m_mid_band, +1, "mean dB of bins 33..47 (2-3 kHz) > train-median"),
]


def auroc(score, label):
    score = np.asarray(score, dtype=np.float64)
    label = np.asarray(label).astype(bool)
    if label.all() or not label.any():
        return float("nan")
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(len(score), dtype=np.float64)
    ranks[order] = np.arange(1, len(score) + 1, dtype=np.float64)
    r_pos = ranks[label].sum()
    n1, n0 = int(label.sum()), int((~label).sum())
    return float((r_pos - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def first_true_class(Y, order):
    """Multi-hot (N,K) -> class index per row via priority `order` (first concept whose label is 1)."""
    out = np.full(len(Y), -1, dtype=np.int64)
    for i, c in enumerate(order):
        out[(out < 0) & (Y[:, c] > 0.5)] = i
    out[out < 0] = len(order) - 1          # nothing active -> last class
    return out


class SGDManual:
    def __init__(self, params, lr):
        self.params = [p for p in params if p.requires_grad]
        self.lr = lr

    def zero_grad(self):
        for p in self.params:
            p.grad = None

    def step(self):
        for p in self.params:
            if p.grad is None:
                raise RuntimeError("no gradient for %s" % p.name)
            p.data = p.data - self.lr * p.grad


def main():
    z = np.load(CACHE)
    X, Y0, split = z["X"], z["Y"], z["split"]
    meta = json.load(open(META))
    old_names = list(meta["concepts"])
    tr, va = np.where(split == 0)[0], np.where(split == 1)[0]

    # --- labels: median split on TRAIN windows only, direction fixed a priori ---
    Y = [Y0]
    names, formulas = list(old_names), [meta["formulas"][n] for n in old_names]
    for name, fn, direction, text in CANDIDATES:
        v = fn(X).astype(np.float32)
        thr = float(np.median(v[tr]))
        lab = (v > thr) if direction > 0 else (v < thr)
        Y.append(lab.astype(np.float32)[:, None])
        names.append(name)
        formulas.append(text)
    Y = np.concatenate(Y, axis=1).astype(np.float32)
    K = Y.shape[1]
    print("windows %d | train %d | val %d | concepts %d" % (len(X), len(tr), len(va), K))

    # answer head: class c = "concept order[c] is the active one", priority = most-prevalent first
    order = list(np.argsort(-Y[tr].sum(axis=0)))
    class_weights = (len(tr) / (2.0 * np.maximum(Y[tr].sum(axis=0), 1.0)))[order].astype(np.float32)

    stubs = [type("C", (), {"name": n, "formula": f, "labels": None})() for n, f in zip(names, formulas)]
    net = AudioNet(stubs, d=64, window=int(meta["w_cols"]), f_bins=int(meta["f_bins"]),
                   seed=SEED, lam_concept=1.0, lam_act=0.0, class_order=order)
    opt = SGDManual(net.parameters(), LR)

    rng = np.random.default_rng(SEED)
    hist = []
    for ep in range(EPOCHS):
        ids = rng.permutation(len(tr))
        tl = tn = 0.0
        for b in range(int(np.ceil(len(ids) / BATCH))):
            idx = ids[b * BATCH:(b + 1) * BATCH]
            tot, parts = net.loss(X[tr[idx]], first_true_class(Y[tr[idx]], order), Y[tr[idx]],
                                  class_weights=class_weights)
            opt.zero_grad()
            tot.backward()
            opt.step()
            tl += float(B.to_cpu(tot.data)) * len(idx)
            tn += len(idx)
        # val
        vh = np.concatenate([B.to_cpu(net.forward(T.Tensor(B.to_dev(X[va[b*BATCH:(b+1)*BATCH]])))[1].data)
                             for b in range(int(np.ceil(len(va) / BATCH)))], axis=0)
        acc = float(np.mean(np.argmax(vh, axis=1) == np.argmax(Y[va], axis=1)))  # concept-argmax readout
        lr_ep = LR * (0.5 if ep >= EPOCHS - 5 else 1.0)
        opt.lr = lr_ep
        hist.append({"epoch": ep, "train_loss": round(tl / tn, 4), "val_concept_acc": round(acc, 4)})
        print("  ep%02d loss %.4f val concept-acc %.4f" % (ep, tl / tn, acc))
        # TRAINING X-RAY: how the model chose its path and reacted to a probe batch, per epoch
        probe = rng.choice(len(tr), size=BATCH, replace=False)
        ph = B.to_cpu(net.forward(T.Tensor(B.to_dev(X[tr[probe]])))[1].data)
        fired = (ph > 0.5).sum(axis=0)
        reaction = "probe batch: concepts fired %s of 9" % (int((fired > BATCH // 2).sum()))
        concept_stats = [{"concept": names[c], "probe_fires": int(fired[c]),
                          "act_mean": round(float(ph[:, c].mean()), 4),
                          "act_std": round(float(ph[:, c].std()), 4)} for c in range(K)]
        train_xray(os.path.join(OUT, "AUDIO-V2-TRAINING-XRAY.jsonl"), ep,
                   {"loss": round(tl / tn, 4), "lr": lr_ep, "val_concept_acc": round(acc, 4)}, concept_stats)

    # --- strict audit on VAL: own-AUROC + own-|corr| vs best-other-|corr| ---
    Yl = np.corrcoef(np.column_stack([vh, Y[va]]), rowvar=False)[:K, K:]
    rows, kept = [], []
    for c in range(K):
        own_auc = auroc(vh[:, c], Y[va, c])
        own_corr = float(Yl[c, c])
        others = [abs(float(Yl[c, j])) for j in range(K) if j != c]
        best_other = max(others) if others else 0.0
        verdict = "ESTABLISHED" if (own_auc >= BAR and own_corr - best_other >= GAP) else "DROPPED"
        rows.append({"concept": names[c], "own_auroc": round(own_auc, 4), "own_corr": round(own_corr, 4),
                     "best_other_corr": round(best_other, 4), "verdict": verdict})
        if verdict == "ESTABLISHED":
            kept.append(names[c])
        print("  %-18s own-auc %.4f own-corr %.4f best-other %.4f -> %s"
              % (names[c], own_auc, own_corr, best_other, verdict))

    os.makedirs(OUT, exist_ok=True)
    save(net, os.path.join(OUT, "audio_v2_ep%d.npz" % (EPOCHS - 1)))
    res = {"arm": "audio_v2_concepts", "seed": SEED, "windows": int(len(X)), "n_train": int(len(tr)),
           "n_val": int(len(va)), "n_concepts": K, "history": hist, "audit": rows,
           "kept": kept, "n_kept": len(kept), "formulas": dict(zip(names, formulas)),
           "honesty_note": "labels are window-local median splits (threshold from TRAIN windows only); "
                           "no file-level or class-level concepts (the 2026-12-05 audit banned them for "
                           "single-voice corpora). audit bar: own-AUROC>=0.65 and own-corr - best-other >= 0.1."}
    path = os.path.join(OUT, "AUDIO-V2-CONCEPTS.json")
    json.dump(res, open(path, "w"), indent=1)
    print("\nkept %d/%d concepts: %s" % (len(kept), K, kept))
    print("saved", path)


if __name__ == "__main__":
    sys.exit(main())
