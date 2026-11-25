"""THE HARNESS: one place where a held-out score can be computed, so it cannot be wired wrongly again.

WHY THIS EXISTS, with the receipts. Twelve instrument bugs were caught in this project, and most were the SAME class: an
experiment built its own evaluation path and quietly scored the wrong windows or the wrong array.

  1  benchmark scored 0.1%          - built an 8-slot input for a 5-slot model
  2  width probe 11.7%              - could not express the output format at all
  3  library 0.00%                  - `v is False` against a numpy bool can never be true
  4  acquisition verdict            - a falsifier that demanded an exact tie
  5  memory recall                  - `slots.mean(axis=0)` is a blur and cannot recall
  6  concept cards                  - claimed 67,484 params for a 9,212-param stub
  7  concept-share lines            - never printed, so P1/P2 were unreadable
  8  step curve "collapse"          - sampler cycled 1,000 windows forever
  9  long-curve verdict             - read gain keys that did not exist
 10  capacity "held-out"            - batch_np scored the TRAINING array
 11  flat-check                      - compared last against best, and best IS last on a falling curve
 12  (this list)

So the harness does three things no experiment may re-implement:
  1. OWNS the data split. Train and held windows come from disjoint token ranges and are carried in separate, named
     objects. There is no code path that can pass a train pool where a held pool is expected - it raises.
  2. OWNS the metric. `evaluate()` is the only way to get a held-out number, and it must be given a HeldSet, not arrays.
  3. OWNS provenance. Every result is written with its corpus file, seeds, pool sizes, backend and parameter count, so a
     number can never again be quoted without its subject.

USAGE (the whole point is that it is 5 lines):
    from lens.harness import Corpus, Model, HeldSet
    c = Corpus(vocab=2000, window=64, seed=1234)
    m = Model(vocab=2000, window=64, d=128, hidden=512, seed=0)
    m.train_steps(c.train, steps=51200)
    print(m.evaluate(c.held))          # <- the only held-out path that exists
"""
import json
import os

import numpy as np

CORPUS_PATH = "data/chat/prepared_mix_ctrl_honest/ids_v12000.npy"


class Split:
    """A named set of window start positions. Carries its own role so it cannot be mistaken for another split."""

    def __init__(self, starts, role, raw, window):
        assert role in ("train", "held"), "role must be 'train' or 'held'"
        self.starts = np.asarray(starts, dtype=np.int64)
        self.role = role
        self._raw = raw                      # the shared token array, read-only by convention
        self.W = window

    def batch(self, idxs):
        x = np.stack([self._raw[s:s + self.W] for s in self.starts[idxs]])
        y = np.array([self._raw[s + self.W] for s in self.starts[idxs]])
        return x, y

    def __len__(self):
        return len(self.starts)


class HeldSet(Split):
    """Marker type. Only `Model.evaluate()` accepts it. Training code that asks for it fails loudly."""

    def __init__(self, starts, raw, window=64):
        super().__init__(starts, "held", raw, window)


class TrainSet(Split):
    def __init__(self, starts, raw, window=64):
        super().__init__(starts, "train", raw, window)


class Corpus:
    """Owns the split. Train windows and held windows come from DISJOINT token ranges, checked, not hoped."""

    def __init__(self, vocab=2000, window=64, seed=1234, n_train=200000, n_held=256,
                 path=CORPUS_PATH, train_tokens=2_000_000, held_tokens=2_000_000):
        self.vocab, self.window = vocab, window
        ids = np.load(path, mmap_mode="r")
        need = train_tokens + held_tokens + window + 2
        if len(ids) < need:
            raise ValueError("corpus too small: need %d tokens, have %d" % (need, len(ids)))
        raw = np.asarray(ids[:need], dtype=np.int64)
        raw = np.where(raw < vocab, raw, 1)               # rare tokens folded into id 1
        self.raw = raw
        rng = np.random.default_rng(seed)
        # DISJOINT BY CONSTRUCTION: train draws from [0, train_tokens), held from [train_tokens, train_tokens+held_tokens)
        tr = rng.integers(0, train_tokens - window - 2, size=n_train)
        he = rng.integers(train_tokens, train_tokens + held_tokens - window - 2, size=n_held)
        if np.intersect1d(tr, he).size:
            raise AssertionError("SPLIT LEAK: train and held start positions overlap")
        if tr.max() + window >= train_tokens or he.min() < train_tokens:
            raise AssertionError("SPLIT LEAK: a window crosses the boundary")
        self.train = TrainSet(tr, raw, window)
        self.held = HeldSet(he, raw, window)
        self.provenance = {"corpus": path, "vocab": vocab, "window": window, "seed": seed,
                           "n_train": int(len(tr)), "n_held": int(len(he)),
                           "train_token_range": [0, train_tokens],
                           "held_token_range": [train_tokens, train_tokens + held_tokens]}


class Model:
    """MLP language model with a backend switch. evaluate() accepts ONLY a HeldSet."""

    def __init__(self, vocab=2000, window=64, d=128, hidden=512, lr=0.05, seed=0, backend="cupy"):
        self.vocab, self.window, self.d, self.hidden, self.lr, self.seed = vocab, window, d, hidden, lr, seed
        if backend == "cupy":
            import cupy as xp
            self.xp, self.dtype, self.backend = xp, xp.float32, "cupy"
        else:
            self.xp, self.dtype, self.backend = np, np.float32, "numpy"
        self.p = self._init()

    def _init(self):
        xp, dt = self.xp, self.dtype
        r = np.random.default_rng(self.seed)
        T, D, H, V = self.window, self.d, self.hidden, self.vocab
        return {
            "E": xp.asarray(r.standard_normal((V, D)) * 0.02, dtype=dt),
            "W1": xp.asarray(r.standard_normal((T * D, H)) * (2.0 / (T * D)) ** 0.5, dtype=dt),
            "b1": xp.zeros(H, dtype=dt),
            "W2": xp.asarray(r.standard_normal((H, V)) * (2.0 / H) ** 0.5, dtype=dt),
            "b2": xp.zeros(V, dtype=dt),
        }

    def n_params(self):
        T, D, H, V = self.window, self.d, self.hidden, self.vocab
        return V * D + T * D * H + H + H * V + V

    def _step(self, x, y):
        xp, p = self.xp, self.p
        T, D = self.window, self.d
        Bn = x.shape[0]
        flat = p["E"][x].reshape(Bn, T * D)
        z1 = flat @ p["W1"] + p["b1"]
        h1 = xp.maximum(z1, 0)
        logits = h1 @ p["W2"] + p["b2"]
        z = logits - logits.max(axis=1, keepdims=True)
        ex = xp.exp(z)
        prob = ex / ex.sum(axis=1, keepdims=True)
        loss = float(-xp.log(prob[xp.arange(Bn), y] + 1e-12).mean())
        d = prob.copy()
        d[xp.arange(Bn), y] -= 1.0
        d /= Bn
        dW2 = h1.T @ d
        db2 = d.sum(axis=0)
        dz1 = (d @ p["W2"].T) * (z1 > 0)
        dW1 = flat.T @ dz1
        db1 = dz1.sum(axis=0)
        dE = xp.zeros_like(p["E"])
        xp.add.at(dE, x, (dz1 @ p["W1"].T).reshape(Bn, T, D))
        for k, g in (("W1", dW1), ("b1", db1), ("W2", dW2), ("b2", db2), ("E", dE)):
            p[k] = p[k] - self.lr * g
        return loss

    def train_steps(self, train_set, steps, batch=8, seed=999):
        if not isinstance(train_set, TrainSet):
            raise TypeError("train_steps() needs a TrainSet. Refusing to train on %r - this guard exists because "
                            "experiments in this project repeatedly trained or evaluated on the wrong split."
                            % type(train_set).__name__)
        xp = self.xp
        rng = np.random.default_rng(seed)
        order = rng.permutation(len(train_set))
        pos, done = 0, 0
        last = None
        while done < steps:
            if pos + batch > len(order):
                order = rng.permutation(len(train_set))
                pos = 0
            sel = order[pos:pos + batch]
            pos += batch
            x, y = train_set.batch(sel)
            last = self._step(xp.asarray(x, dtype=xp.int64), xp.asarray(y, dtype=xp.int64))
            done += 1
        if self.backend == "cupy":
            self.xp.cuda.Stream.null.synchronize()
        return last

    def evaluate(self, held_set, batch=32):
        """THE ONLY held-out path. Requires a HeldSet; a TrainSet raises. Returns mean cross-entropy."""
        if not isinstance(held_set, HeldSet):
            raise TypeError("evaluate() needs a HeldSet. You passed %r. Scoring training windows and calling it "
                            "held-out is instrument bug 10 in this project - it cannot happen here."
                            % type(held_set).__name__)
        xp, p = self.xp, self.p
        T, D = self.window, self.d
        tot, n = 0.0, 0
        for i in range(0, len(held_set), batch):
            idxs = np.arange(i, min(i + batch, len(held_set)))
            x, y = held_set.batch(idxs)
            Bn = x.shape[0]
            flat = p["E"][xp.asarray(x, dtype=xp.int64)].reshape(Bn, T * D)
            h1 = xp.maximum(flat @ p["W1"] + p["b1"], 0)
            logits = h1 @ p["W2"] + p["b2"]
            z = logits - logits.max(axis=1, keepdims=True)
            logp = z - xp.log(xp.exp(z).sum(axis=1, keepdims=True))
            yy = xp.asarray(y, dtype=xp.int64)
            tot += float(-xp.take_along_axis(logp, yy[:, None], axis=1).mean()) * Bn
            n += Bn
        return tot / n

    def to_json(self, corpus, heldout, extra=None):
        out = {"backend": self.backend, "params": self.n_params(), "d": self.d, "hidden": self.hidden,
               "lr": self.lr, "seed": self.seed, "heldout": heldout, **corpus.provenance}
        if extra:
            out.update(extra)
        return out


def write_result(path, payload):
    """Every result carries its provenance. A number without its subject is not a result."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(payload, f, indent=1)
    return path
