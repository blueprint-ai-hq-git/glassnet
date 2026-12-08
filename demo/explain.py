#!/usr/bin/env python3
"""GlassNet demo - one command, one answer, every number that produced it.

    python3 demo/explain.py "is this thing working or should i be worried about the weather tomorrow"

What it prints: the words it read, the word it would say next, then that word's logit broken into the named concepts that produced it and a
residual showing nothing is missing. The answer layer of this checkpoint is trimmed to a median of 13 wired concepts per word, so the list you
see is short enough to read.
"""
import json, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "lens"), os.path.join(ROOT, "lens", "scripts")]
CKPT = os.path.join(ROOT, "models", "readable_text_13wire_mass90.npz")
DATA = os.path.join(ROOT, "data", "chat", "prepared_bpe")


def load_vocab():
    v = json.load(open(os.path.join(DATA, "vocab_v12000.json")))
    if isinstance(v, dict):
        return v
    return {tok: i for i, tok in enumerate(v)}


def concept_names():
    try:
        # GROUND TRUTH FIRST: prefer the concept list carried by the checkpoint itself.
        try:
            if NET is not None and getattr(NET, "concepts", None) and len(NET.concepts) == NET.K:
                return [str(c.name) for c in NET.concepts]
        except Exception:
            pass
        from chat_concepts_wide import DEFS
        # ALIGNMENT FIX (2026-12-09): the trainer kept 42 of 43 concepts and dropped mentions_a_name, so taking the
        # first K names shifts every column from index 15 onward by one. Drop the dropped concept explicitly.
        DROPPED_BY_TRAINING = ["mentions_a_name"]
        return [n for n in DEFS if n not in DROPPED_BY_TRAINING]
    except Exception as ex:
        return None


def main():
    text = " ".join(sys.argv[1:]).strip() or "is this thing working or should i be worried about the weather tomorrow"
    import lens
    if not os.path.exists(CKPT):
        # a stranger running this from a fresh clone has no checkpoint; fetch the published one rather than failing
        from huggingface_hub import hf_hub_download
        os.makedirs(os.path.dirname(CKPT), exist_ok=True)
        path = hf_hub_download(repo_id="blueprint-ai-hq-main/glassnet-readable-13wire",
                               filename="readable_text_13wire_mass90.npz")
        CKPT_USE = path
    else:
        CKPT_USE = CKPT
    net = lens.load(CKPT_USE, device="cpu")
    vocab = load_vocab()
    W = int(getattr(net, "W", 64))
    words = text.lower().split()
    ids, kept = [], []
    for w in words:
        if w in vocab:
            ids.append(vocab[w]); kept.append(w)
    if not ids:
        print("none of those words are in this model's 6,256-word vocabulary; try simpler wording")
        return 1
    ids = ids[-W:]
    kept = kept[-W:]
    X = np.asarray([ids + [0] * (W - len(ids))], dtype=np.int64)
    out = net.forward_arrays(X)
    L = np.asarray(out["logits"])
    # the forward pass may return logits for every position or only the last one; handle both rather than guessing
    logits = L[0] if L.ndim == 2 else L
    inv = {i: t for t, i in vocab.items()}
    top = int(np.argmax(logits))

    # concept activations at this position, and each concept's contribution to the chosen word
    C = np.asarray(out["concepts"]) if "concepts" in out else None
    conc = (C[0] if C.ndim == 2 else C) if C is not None else None
    A = np.asarray(net.answer.W.data, dtype=np.float64)
    b = np.asarray(net.answer.b.data, dtype=np.float64)
    names = concept_names()

    dropped = [w for w in words if w not in vocab]
    print("read:      %s" % " ".join(kept))
    if dropped:
        print("ignored:   %s   (not in this model's 6,256-word vocabulary)" % " ".join(dropped))
    print("says next: %r   (logit %+.6f)" % (inv.get(top, "?"), float(logits[top])))
    if conc is None:
        print("this checkpoint did not return concept activations; cannot break the answer down")
        return 1
    contrib = conc.astype(np.float64) * A[:, top]
    order = np.argsort(-np.abs(contrib))
    print("\nbecause, in order of how much each concept moved that word:")
    total = 0.0
    shown = 0
    for k in order:
        if A[k, top] == 0.0:
            continue                       # a cut wire: this concept does not speak about this word at all
        nm = names[k] if names and k < len(names) else "concept_%d" % k
        print("   %-26s activation %+7.4f  x weight %+8.4f  = %+8.4f" % (nm, conc[k], A[k, top], contrib[k]))
        total += contrib[k]; shown += 1
    print("   %-26s %34s%+8.4f" % ("bias", "", float(b[top])))
    print("   %-26s %34s%+8.4f" % (("sum of %d wired concepts" % shown), "", total + float(b[top])))
    resid = float(logits[top]) - (total + float(b[top]))
    print("   %-26s %34s%+8.2e   %s" % ("residual", "", resid, "EXACT" if abs(resid) < 1e-4 else "MISMATCH"))
    print("\n%d of %d concepts are wired to this word; every other one contributes exactly zero." % (shown, A.shape[0]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
