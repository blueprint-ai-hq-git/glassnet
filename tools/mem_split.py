#!/usr/bin/env python3
"""tools/mem_split.py - does a SEPARATE memorisation store stop language learning from overwriting memory?

The problem this exists for (measured on this project earlier): the copy ability peaked at **70.2%** held-out at step 1000 and
decayed to **46.5%** by step 4000 while language kept improving. No checkpoint had both. Yahya's proposal: keep the memorised
facts in their own part of the model so training the language part cannot overwrite them.

This is the smallest experiment that can settle whether the idea works, with everything checkable:

  MEMORY TASK   32 fixed key -> value pairs, trained to 100% first. Recall is measured on all 32 every eval.
  LANGUAGE TASK a 2-gram chain over the same vocabulary, plenty of data, improving throughout.
  ARM "joint"   one network does both tasks through shared parameters (this is what the project does today).
  ARM "split"   the language network has its own parameters; the 32 facts live in their own table that ONLY the memory task
                updates, so language training cannot touch them by construction.

Prediction written before the run: the joint arm's recall falls by >= 20 points from its peak while language improves, and the
split arm keeps recall >= 97% while reaching the same language accuracy.

Usage: mem_split.py --arm {joint,split} --steps N --seed S [--out runs/mem]
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from glassnet.optim import SGD                      # noqa: E402
from glassnet.losses import cross_entropy           # noqa: E402
from glassnet.tensor import Tensor, add, matmul, mul, relu, embedding, sum_axis  # noqa: E402

N_KEYS = 32                 # overridden by --keys
N_VAL = 32
SEP = 64
V = 65
CTX = 3


def set_sizes(n_keys):
    """Size the vocabulary from the fact count. The first version used 32 facts and a 48-wide hidden layer, and BOTH arms reached
    100% recall and 100% language - the tasks did not compete for anything, so it could not test interference at all. The fact
    count is now a parameter and the model is deliberately small."""
    global N_KEYS, N_VAL, SEP, V
    N_KEYS = N_VAL = n_keys
    SEP = 2 * n_keys
    V = 2 * n_keys + 1


def sig(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60, 60)))


def make_facts(seed):
    rng = np.random.default_rng(seed)
    keys = np.arange(N_KEYS)
    vals = N_VAL + rng.permutation(N_VAL)
    return keys, vals


def make_language(seed):
    """A fixed 2-gram chain: next[t] is deterministic, so the language task is learnable but has no shortcut."""
    rng = np.random.default_rng(seed + 1000)
    table = rng.integers(0, 64, size=64)
    return table


class Model:
    """Shared trunk for language; optional separate memory table."""

    def __init__(self, arm, d=24, hidden=48, seed=0):
        rng = np.random.default_rng(seed)
        self.arm = arm
        self.d, self.hidden = d, hidden
        self.E = Tensor((rng.standard_normal((V, d)) * 0.3).astype(np.float32), requires_grad=True, name="E")
        self.Wpos = [Tensor((rng.standard_normal((d, hidden)) / np.sqrt(d)).astype(np.float32),
                            requires_grad=True, name="Wpos%d" % t) for t in range(CTX)]
        self.b1 = Tensor(np.zeros(hidden, dtype=np.float32), requires_grad=True, name="b1")
        self.W2 = Tensor((rng.standard_normal((hidden, V)) / np.sqrt(hidden)).astype(np.float32),
                         requires_grad=True, name="W2")
        self.b2 = Tensor(np.zeros(V, dtype=np.float32), requires_grad=True, name="b2")
        if arm == "split":
            # the separated memorisation store: its OWN key embedding plus its own read-out, so no language gradient can reach it.
            # Sharing E was a half-measure: language training then still rewrote the representation the facts were read from.
            self.Em = Tensor((rng.standard_normal((V, d)) * 0.3).astype(np.float32), requires_grad=True, name="Em")
            self.Wm = Tensor((rng.standard_normal((d, V)) / np.sqrt(d)).astype(np.float32),
                             requires_grad=True, name="Wm")
            self.bm = Tensor(np.zeros(V, dtype=np.float32), requires_grad=True, name="bm")

    def language_parameters(self):
        return [self.E, self.W2, self.b1, self.b2] + self.Wpos

    def memory_parameters(self):
        if self.arm == "split":
            return [self.Em, self.Wm, self.bm]     # nothing shared with the language network
        return self.language_parameters()           # joint: memory training moves the same weights as language

    def language_logits(self, ids):
        acc = self.b1
        for t in range(ids.shape[1]):
            acc = add(acc, matmul(embedding(self.E, ids[:, t]), self.Wpos[t]))
        return add(matmul(relu(acc), self.W2), self.b2)

    def memory_logits(self, key_ids):
        e = embedding(self.Em if self.arm == "split" else self.E, key_ids)
        if self.arm == "split":
            return add(matmul(e, self.Wm), self.bm)
        # joint arm: the key is pushed through the SAME trunk and the SAME output head the language task uses, so language
        # gradients rewrite the facts. This is the honest shared-parameter model, not a strawman with its own projection.
        h = relu(add(self.b1, matmul(e, self.Wpos[0])))
        return add(matmul(h, self.W2), self.b2)


def zero_missing(opt):
    """Straight-SGD insists every parameter it holds has a gradient. A task that does not touch a parameter has none, which is a
    zero gradient and therefore no update - fill it explicitly rather than teaching the optimiser to skip silently."""
    for p in opt.params:
        if p.grad is None:
            p.grad = np.zeros_like(p.data)


def eval_all(model, keys, vals, lang, rng):
    kl = model.memory_logits(keys)          # 1-D key ids -> (N, d) embeddings
    pred = kl.data.argmax(axis=1)
    recall = float((pred == vals).mean())
    seqs = rng.integers(0, 64, size=(400, CTX))
    nxt = lang[seqs[:, -1]]
    ll = model.language_logits(seqs.astype(np.int64))
    lang_acc = float((ll.data.argmax(axis=1) == nxt).mean())
    return recall, lang_acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["joint", "split"], required=True)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--warm", type=int, default=300, help="memory-only warm-up steps first")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=0.08)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/mem")
    ap.add_argument("--keys", type=int, default=32, help="number of key->value facts to memorise")
    ap.add_argument("--hidden", type=int, default=48)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    set_sizes(args.keys)
    rng = np.random.default_rng(args.seed)

    keys, vals = make_facts(args.seed)
    lang = make_language(args.seed)
    model = Model(args.arm, d=24, hidden=args.hidden, seed=args.seed)
    opt_mem = SGD(model.memory_parameters(), lr=args.lr)
    opt_lang = SGD(model.language_parameters(), lr=args.lr)

    # phase 1: learn the facts (both arms identical here)
    for step in range(args.warm):
        kb = keys[rng.integers(0, N_KEYS, size=args.batch)]
        loss = cross_entropy(model.memory_logits(kb), vals[np.searchsorted(keys, kb)])
        opt_mem.zero_grad(); loss.backward(); zero_missing(opt_mem); opt_mem.step()
    peak = eval_all(model, keys, vals, lang, rng)
    print("after memory warm-up: recall %.1f%%  language %.1f%%" % (100 * peak[0], 100 * peak[1]), flush=True)

    # phase 2: language training, with a small memory rehearsal stream for the joint arm to be fair
    best_lang = peak[1]
    recall_at_best_lang = peak[0]
    trace = []
    for step in range(args.steps):
        sb = rng.integers(0, 64, size=(args.batch, CTX)).astype(np.int64)
        nxt = lang[sb[:, -1]]
        loss = cross_entropy(model.language_logits(sb), nxt)
        opt_lang.zero_grad(); loss.backward(); zero_missing(opt_lang); opt_lang.step()
        # NO memory rehearsal in phase 2. The first version rehearsed every step, which prevents forgetting by construction and
        # measured nothing: both arms reached ~100% recall. The real situation that produced the 70.2% -> 46.5% decay is
        # memory first, then language training only.
        if (step + 1) % 300 == 0:
            r, l = eval_all(model, keys, vals, lang, rng)
            trace.append(dict(step=step + 1, recall=r, lang=l))
            if l > best_lang:
                best_lang, recall_at_best_lang = l, r
            print("  step %4d  recall %5.1f%%  language %5.1f%%" % (step + 1, 100 * r, 100 * l), flush=True)

    r_end, l_end = eval_all(model, keys, vals, lang, rng)
    min_recall = min(t["recall"] for t in trace) if trace else peak[0]
    out = dict(arm=args.arm, seed=args.seed, steps=args.steps, warm=args.warm, lr=args.lr,
               recall_peak=peak[0], recall_end=r_end, recall_min=min_recall,
               recall_drop=peak[0] - min_recall,
               lang_peak=best_lang, recall_at_best_lang=recall_at_best_lang, lang_end=l_end,
               trace=trace)
    print("RESULT " + json.dumps({k: v for k, v in out.items() if k != "trace"}), flush=True)
    with open(os.path.join(args.out, "mem_%s_s%d.json" % (args.arm, args.seed)), "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
