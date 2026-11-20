#!/usr/bin/env python3
"""glass_lm.py - train OUR OWN block on real text, end to end, with nothing hidden.

The pieces, all ours:
  * token embedding + LEARNED position embedding  (tied output: logits = h @ E.T, so no second table)
  * N GlassBlocks (our attention + MLP + LayerNorm, gradients certified in lens/glass_grad.py)
  * our own momentum SGD, written here
  * a held-out score AND a matched constant baseline, because an accuracy with no baseline is not a result

GATE (written before the run): held-out accuracy must beat the matched constant by more than 0.
Falsifier: if held-out accuracy is at or below the constant, the block does not learn and the cause must be found before any
architecture work continues - the numbers are printed for every checkpointed step, and the constant is printed beside them.

Usage:
  PYTHONPATH=. .venv-gpu/bin/python3 -u lens/glass_lm.py --steps 400 --d 64 --layers 2 --T 32 --windows 20000
"""
import argparse
import math
import os
import sys
import time

import numpy as np

ROOT = "/run/media/yahya/HARD DISK 4/GlassNet"
sys.path.insert(0, ROOT)
# chat_data lives in lens/scripts; ROOT/lens itself is deliberately NOT added because it shadows the real `cuda` package
# (measured problem in this project), so only the scripts subdirectory goes on the path.
sys.path.insert(0, os.path.join(ROOT, "lens", "scripts"))
os.environ.setdefault("CHAT_DATA_DIR", "/run/media/yahya/HARD DISK 4/GlassNet/data/chat/prepared_mix_ctrl_honest")

from lens.glass_block import layernorm
from lens.glass_grad import forward_record, backward_record, ln_backward


class Momentum:
    """Our own optimizer: plain momentum SGD. Nothing borrowed."""

    def __init__(self, params, lr=0.01, momentum=0.9):
        self.params, self.lr, self.momentum = params, lr, momentum
        self.vel = {k: np.zeros_like(v) for k, v in params.items()}

    def step(self, grads):
        for k, v in self.params.items():
            g = grads.get(k)
            if g is None:
                continue
            self.vel[k] = self.momentum * self.vel[k] - self.lr * g
            v += self.vel[k]


class GlassLM:
    def __init__(self, vocab, d=64, layers=2, n_heads=4, d_mlp=128, T=32, seed=0):
        self.V, self.d, self.L, self.H, self.d_mlp, self.T = vocab, d, layers, n_heads, d_mlp, T
        rng = np.random.default_rng(seed)
        s = 1.0 / math.sqrt(d)
        self.p = {"E": (rng.standard_normal((vocab, d)) * 0.02).astype(np.float64),
                  "P": (rng.standard_normal((T, d)) * 0.01).astype(np.float64)}
        for l in range(layers):
            for name in ("Wq", "Wk", "Wv", "Wo", "W1", "W2", "ln1_scale", "ln1_shift", "ln2_scale", "ln2_shift"):
                if name in ("W1",):
                    arr = (rng.standard_normal((d, d_mlp)) * s)
                elif name in ("W2",):
                    arr = (rng.standard_normal((d_mlp, d)) * s)
                elif name in ("ln1_scale", "ln2_scale"):
                    arr = np.ones(d)
                elif name in ("ln1_shift", "ln2_shift"):
                    arr = np.zeros(d)
                else:
                    arr = (rng.standard_normal((d, d)) * s)
                self.p["%s_%d" % (name, l)] = arr.astype(np.float64)
        # BUG FIXED (2026-11-20 15:20): these used to live outside self.p, so the optimizer never stepped them - two parameter
        # vectors that looked trainable and were not. They are now in self.p like everything else, which also makes them visible
        # to n_params() and to the anatomy inventory.
        self.p["lnf_scale"] = np.ones(d)
        self.p["lnf_shift"] = np.zeros(d)

    def block_params(self, l):
        return {n: self.p["%s_%d" % (n, l)] for n in ("Wq", "Wk", "Wv", "Wo", "W1", "W2",
                                                      "ln1_scale", "ln1_shift", "ln2_scale", "ln2_shift")}

    def n_params(self):
        return sum(int(v.size) for k, v in self.p.items() if k != "__n")

    def forward(self, toks, target_mask=None):
        """toks: (B, T) int. Returns logits (B, T, V) and a record for backward."""
        B, T = toks.shape
        x = self.p["E"][toks] + self.p["P"][:T][None, :, :]          # (B,T,d)
        recs = []
        h = x.reshape(B * T, self.d)
        for l in range(self.L):
            h, rec = forward_record(h, self.block_params(l), self.H, norm=True)
            recs.append(rec)
        hn = layernorm(h, self.p["lnf_scale"], self.p["lnf_shift"])
        logits = hn @ self.p["E"].T                                  # tied output: same table, no extra matrix
        return logits.reshape(B, T, self.V), (toks, recs, hn, h)

    def loss_and_grads(self, toks, tgts, unk=-1):
        """Cross entropy with <unk> targets excluded, plus gradients for every named tensor."""
        B, T = toks.shape
        logits, (toks_r, recs, hn, h_flat) = self.forward(toks)
        V = self.V
        lg = logits.reshape(-1, V)
        tg = tgts.reshape(-1)
        mask = (tg != unk)
        n = int(mask.sum())
        if n == 0:
            return None, None, 0
        z = lg - lg.max(axis=1, keepdims=True)
        ez = np.exp(z)
        pr = ez / ez.sum(axis=1, keepdims=True)
        loss = float(-np.log(pr[np.arange(len(tg)), tg] + 1e-12)[mask].mean())
        acc = float((pr.argmax(axis=1)[mask] == tg[mask]).mean())

        dlg = pr.copy()
        dlg[mask, tg[mask]] -= 1.0
        dlg[~mask] = 0.0
        dlg /= max(n, 1)

        grads = {}
        # tied output: logits = hn @ E.T
        grads["E"] = dlg.T @ hn                                       # (V,d)
        dhn = dlg @ self.p["E"]                                       # (BT,d)
        # final layernorm
        dh, g_ln_f_scale, g_ln_f_shift = ln_backward(dhn, h_flat, self.p["lnf_scale"])
        grads["lnf_scale"] = g_ln_f_scale
        grads["lnf_shift"] = g_ln_f_shift

        # blocks in reverse
        for l in reversed(range(self.L)):
            dh, g = backward_record(dh, recs[l], self.block_params(l), self.H)
            for k, v in g.items():
                grads["%s_%d" % (k, l)] = v

        # embeddings: token table gets both the tied-output gradient and the lookup gradient
        dE_lookup = np.zeros_like(self.p["E"])
        np.add.at(dE_lookup, toks.reshape(-1), dh.reshape(-1, self.d))
        grads["E"] = grads["E"] + dE_lookup
        dP = np.zeros_like(self.p["P"])
        dP[:T] = dh.reshape(B, T, self.d).sum(axis=0)
        grads["P"] = dP
        return loss, acc, grads

    def apply(self, grads, opt):
        # every gradient key must correspond to a real tensor in self.p - refuse to silently drop one
        missing = [k for k in grads if k not in self.p]
        if missing:
            raise SystemExit("gradients with no matching parameter: %s" % missing)
        opt.step(grads)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--d-mlp", type=int, default=128)
    ap.add_argument("--T", type=int, default=32)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--windows", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=50)
    a = ap.parse_args()

    import chat_data
    t0 = time.time()
    dat = chat_data.build()
    vocab, ids, bounds, split = dat["vocab"], dat["ids"], dat["bounds"], dat["split"]
    UNK = vocab.get("<unk>", 0) if isinstance(vocab, dict) else 0
    Xtr = chat_data.make_windows(ids, bounds, split, a.T + 1, which=0, max_windows=a.windows, seed=a.seed)[0]
    Xva = chat_data.make_windows(ids, bounds, split, a.T + 1, which=1, max_windows=max(a.windows // 5, 200), seed=99)[0]
    V = len(vocab) if not isinstance(vocab, int) else vocab
    print("data: train %s windows, held-out %s, vocab %d, load %.1fs"
          % (format(len(Xtr), ","), format(len(Xva), ","), V, time.time() - t0))

    # MATCHED CONSTANT BASELINE. BUG FIXED (2026-11-20 15:25): the first version counted EVERY target including <unk> and picked
    # token 0, which never occurs as a scored target - so the baseline came out 0.00% and "BEATS constant by +4.91" was worthless,
    # because a constant that scores zero can be beaten by any model that predicts at all. The baseline is now built the way the
    # rest of this project builds it: the most frequent target ON TRAIN AFTER EXCLUDING <unk>, scored on the same <unk>-excluded
    # held-out targets the model is scored on. If the two denominators differ, the comparison is not matched.
    tr_tg = Xtr[:, 1:].reshape(-1)
    tr_tg = tr_tg[tr_tg != UNK]
    const_tok = int(np.bincount(tr_tg, minlength=V).argmax())
    va_tg = Xva[:, 1:].reshape(-1)
    va_mask = va_tg != UNK
    const_acc = float((va_tg[va_mask] == const_tok).mean())
    print("baseline construction: %s scored targets on train (after <unk>), most frequent = token %d, %s held-out scored targets"
          % (format(len(tr_tg), ","), const_tok, format(int(va_mask.sum()), ",")))
    print("matched constant baseline (always predict token %d): held-out %.2f%%" % (const_tok, 100 * const_acc))

    lm = GlassLM(V, d=a.d, layers=a.layers, n_heads=a.heads, d_mlp=a.d_mlp, T=a.T, seed=a.seed)
    opt = Momentum(lm.p, lr=a.lr, momentum=0.9)
    print("model: %s parameters in %d named tensors (E %s + P %s + %d blocks)"
          % (format(lm.n_params(), ","), len(lm.p), format(lm.p["E"].size, ","), format(lm.p["P"].size, ","), a.layers))

    rng = np.random.default_rng(a.seed + 1)
    for step in range(1, a.steps + 1):
        idx = rng.integers(0, len(Xtr), size=a.batch)
        chunk = Xtr[idx]
        loss, acc, grads = lm.loss_and_grads(chunk[:, :a.T], chunk[:, 1:], unk=UNK)
        if grads is None:
            continue
        lm.apply(grads, opt)
        if step % a.log_every == 0 or step == 1:
            print("step %4d/%d  loss %.4f  train acc %.2f%%  %.1fs"
                  % (step, a.steps, loss, 100 * acc, time.time() - t0), flush=True)

    # held-out evaluation
    losses, accs = [], []
    for i in range(0, len(Xva), 32):
        chunk = Xva[i:i + 32]
        l, ac, _ = lm.loss_and_grads(chunk[:, :a.T], chunk[:, 1:], unk=UNK)
        if l is not None:
            losses.append(l)
            accs.append(ac)
    hl, ha = float(np.mean(losses)), float(np.mean(accs))
    print("\nHELD-OUT  loss %.4f  acc %.2f%%   |  matched constant %.2f%%   delta %+.2f  -> %s"
          % (hl, 100 * ha, 100 * const_acc, 100 * (ha - const_acc),
             "BEATS constant" if ha > const_acc else "AT OR BELOW constant - GATE FAILED"))
    return 0 if ha > const_acc else 1


if __name__ == "__main__":
    raise SystemExit(main())
