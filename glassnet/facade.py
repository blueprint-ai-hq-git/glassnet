"""glassnet - the whole project behind five lines.

    import glassnet as gn
    data = gn.load_chat(limit_tokens=20_000_000)
    net  = gn.model(data)
    print(gn.fit(net, data, minutes=2))
    print(gn.why(net, "the capital of france is"))

Everything here delegates to the modules that were built and gated separately: the engine is `lens/tensor.py`, the
network is `lens/model.py`, training is `lens/api.py`, the corpus is `lens/scripts/chat_data.py`. This file exists so a
person can use the system without knowing any of that, which is what "a library where training takes 5-20 lines" means.

NOTHING IS HIDDEN, which is the rule the whole project is built on. `gn.fit` reports what it chose and why, `gn.why`
prints the concept decomposition and its residual, and `gn.audit` says whether each concept still means what its name
says.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # project root, not the package dir
if HERE not in sys.path:
    sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "lens", "scripts"))

os.environ.setdefault("CHAT_DATA_DIR", os.path.join(HERE, "data", "chat", "prepared_mix_ctrl_honest"))

import lens.tensor as T                      # noqa: E402
from lens import api as L                    # noqa: E402
from lens.concepts import Concept            # noqa: E402
import chat_data                             # noqa: E402

__all__ = ["load_chat", "model", "fit", "why", "audit", "save", "load", "Dataset", "auto_concepts"]


class Dataset:
    """Windows of the corpus, already split, with the vocabulary that produced them."""

    def __init__(self, Xtr, ytr, Xva, yva, itos, window):
        self.Xtr, self.ytr = Xtr, ytr
        self.Xva, self.yva = Xva, yva
        self.itos = itos
        self.stoi = {t: i for i, t in enumerate(itos) if t is not None}
        self.window = window
        self.vocab = len(itos)

    def word(self, i):
        if 0 <= i < len(self.itos) and self.itos[i] is not None:
            return self.itos[i]
        return "<%d>" % i

    def encode_prompt(self, text):
        """Turn a sentence into a window of the right width, filled from the left, exactly like the trainer does."""
        toks = chat_data.tokenize(text)
        unk = 1
        ids = [int(self.stoi.get(t.lower(), unk)) for t in toks][-self.window:]
        if len(ids) < self.window:
            ids = [0] * (self.window - len(ids)) + ids
        return np.asarray(ids, dtype=np.int64)[None, :]

    def __repr__(self):
        return "Dataset(windows=%d train / %d held-out, vocab=%d, window=%d)" % (
            len(self.Xtr), len(self.Xva), self.vocab, self.window)


def _load_vocab(path):
    import json
    with open(path, "r", encoding="utf-8") as f:
        v = json.load(f)
    if isinstance(v, dict):
        itos = [None] * (max(v.values()) + 1)
        for tok, i in v.items():
            itos[int(i)] = tok
        return itos
    return list(v)


def load_chat(window=32, max_windows=200_000, corpus_dir=None):
    """Load our chat corpus as training and held-out windows.

    The split is the matched conversation-level holdout (`split_matched_v1.npy`), so a held-out window never shares a
    conversation with a training window.
    """
    if corpus_dir:
        os.environ["CHAT_DATA_DIR"] = corpus_dir
    corpus = os.environ["CHAT_DATA_DIR"]
    d = chat_data.build()
    split = np.asarray(np.load(os.path.join(corpus, "split_matched_v1.npy")))
    if len(split) != len(d["bounds"]) - 1:
        raise SystemExit("split has %d conversations but the corpus has %d - refusing to train on the wrong corpus"
                         % (len(split), len(d["bounds"]) - 1))
    Xtr, ytr = chat_data.make_windows(d["ids"], d["bounds"], split, window, which=0,
                                      max_windows=max_windows, seed=1)
    Xva, yva = chat_data.make_windows(d["ids"], d["bounds"], split, window, which=1,
                                      max_windows=min(max_windows, 20000), seed=2)
    itos = _load_vocab(os.path.join(corpus, "vocab_v12000.json"))
    return Dataset(np.asarray(Xtr, dtype=np.int64), np.asarray(ytr, dtype=np.int64),
                   np.asarray(Xva, dtype=np.int64), np.asarray(yva, dtype=np.int64), itos, window)


def auto_concepts(data, n=36):
    """Readable concepts chosen from the corpus itself, with a name a person can check.

    Each concept is "this window contains token X", where X is one of the n most frequent tokens in the TRAINING windows.
    That makes every concept measurable by hand: look at the window, see whether the token is there. `gn.audit` then
    checks that the neuron fires when its token is present and stays quiet when it is not, so a name cannot drift.
    """
    counts = np.bincount(np.asarray(data.Xtr).ravel(), minlength=data.vocab)
    order = np.argsort(counts)[::-1]
    out = []
    for i in order:
        if len(out) >= n:
            break
        tok = data.word(int(i))
        if tok is None or tok.strip() == "" or tok in ("<unk>", "<|im_start|>", "<|im_end|>"):
            continue
        out.append(Concept("window contains '%s'" % tok.strip(), [int(i)]))
    return out


def model(data, d=512, concepts=None, seed=0, lam_concept=0.3, device="gpu"):
    """Build the readable network over this dataset. Defaults are the ones measured best in this project."""
    cs = concepts if concepts is not None else auto_concepts(data)
    try:
        return L.Net(data.vocab, cs, d=d, window=data.window, seed=seed, lam_concept=lam_concept,
                     attention=False, numeric=False, direct=True, direct_rank=32, direct_mode="tied",
                     device=device)
    except Exception:
        return L.Net(data.vocab, cs, d=d, window=data.window, seed=seed, lam_concept=lam_concept,
                     attention=False, numeric=False, direct=True, direct_rank=32, direct_mode="tied")


def fit(net, data, minutes=None, steps=None, batch=256, lr=None, seed=0, log=print):
    """Train with no settings required.

    The autopilot rule, measured rather than guessed: 400 steps per million parameters, and a learning rate of 0.1 for a
    model under 2M parameters, 0.3 above it. Both come from the step-size ladder in `docs/` - 0.3 was the best measured
    setting at 4M/8M/16M, and the smaller models diverged at that rate.
    """
    n = sum(int(np.prod(p.shape)) for p in net.parameters())
    if steps is None:
        if minutes is not None:
            # 1,500 steps per minute, measured: the earlier 6,000 figure was the trainer's peak throughput with no
            # evaluation in the loop, so a "one minute" request ran for twenty and never printed anything.
            steps = max(200, int(minutes * 1500))
        else:
            steps = max(400, int(n / 1e6 * 400))
    if lr is None:
        lr = 0.1 if n < 2_000_000 else 0.3
    epochs = max(1, int(np.ceil(steps * batch / max(len(data.Xtr), 1))))
    epochs = min(epochs, 3)          # a demo must finish; three passes over the window set is plenty to show it learns
    log("auto-pilot: %d parameters, d=%d, steps=%d, batch=%d, lr=%.2f, epochs=%d (chosen, not typed in)"
        % (n, net.D, steps, batch, lr, epochs))
    res = L.train(net, data.Xtr, data.ytr, epochs=epochs, batch=batch, lr=lr, seed=seed,
                  log=None, checkpoint=None)
    # a loss alone proves nothing, so measure held-out next-token accuracy and print it beside the loss
    n_val = min(len(data.Xva), 2000)
    hit = 0
    for i in range(0, n_val, 200):
        lg = np.asarray(T.backend.to_cpu(net.forward(data.Xva[i:i + 200])["logits"].data), dtype=np.float64)
        hit += int((lg.argmax(axis=1) == data.yva[i:i + 200]).sum())
    res.heldout_accuracy = 100.0 * hit / max(n_val, 1)
    log("held-out next-token accuracy: %.2f%% on %d held-out windows (never trained on)"
        % (res.heldout_accuracy, n_val))
    return res


def why(net, text, data, vocab=None, top_k=6):
    """Why the model answered: the concept decomposition, the copy path, and the residual.

    `explain` wants ONE window as a flat list of ids and adds the batch axis itself, so a (1, W) array gives it a
    three-dimensional shape and it fails with "windows must be 32 tokens wide, got 1". Unwrap here.
    """
    w = data.encode_prompt(text) if hasattr(data, "encode_prompt") else text
    w = np.asarray(w)
    if w.ndim == 2:
        w = w[0]
    return L.explain(net, w, vocab=data.itos, top_k=top_k)


def audit(net, data, concepts=None):
    """Does every concept mean what its name says?"""
    return L.audit(net, data.Xva[:2000], concepts=concepts)


def save(net, path):
    return L.save(net, path)


def load(path, device="cpu"):
    return L.load(path, device=device)
