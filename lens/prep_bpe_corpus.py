"""Build a prepared corpus with the from-scratch BPE tokeniser, so the model can never emit <unk>.

WHY THIS EXISTS (measured, not argued)
    The word tokeniser has a fixed 12,000-word vocabulary, so 2.28% of training tokens are <unk> and - much worse - 33.3% of the
    tokens the model GENERATES are <unk>. It has learned "<unk>" as an "I do not know" sink and spends a third of its output on
    it. A byte-level BPE has no unknown token at all: every byte is representable, so the defect is removed by construction.

THE HONEST HISTORY
    BPE was falsified in this project before, but on EFFICIENCY: held-out word-level 59,911 positions at 4.019 chars/token versus
    our BPE 61,773 at 3.898, i.e. BPE was 3.1% worse on our own text, because the corpus was tokenised with the word vocabulary in
    the first place. That finding stands and is not contradicted here. It was never a test of coverage, and coverage is the defect
    we are now trying to fix. The trade being measured is explicit: about 3% more tokens in exchange for 0% unknown.

WHAT IT WRITES
    The same layout the trainer already reads (ids/bounds/split/vocab/meta), so this is a data change and not a trainer fork.
"""

import gzip
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "lens", "scripts"))
from bpe_from_scratch import train_bpe, build_ranks, encode, decode  # noqa: E402

CH = os.path.join(ROOT, "data", "chat")
OUT = os.path.join(ROOT, "data", "chat", "prepared_bpe")
MERGES = int(os.environ.get("BP_MERGES", "6000"))
VAL_FRAC = 0.02
MAX_CHARS = 4000


def conversations():
    """Same sources the word corpus uses, plus oasst2 english human conversations when BP_EXTRA=1."""
    files = ["hh_rlhf_helpful_train.jsonl.gz", "hh_rlhf_harmless_train.jsonl.gz"]
    for name in files:
        p = os.path.join(CH, name)
        if not os.path.exists(p):
            continue
        with gzip.open(p, "rt") as f:
            for line in f:
                try:
                    d = json.loads(line)
                except Exception:
                    continue
                t = (d.get("chosen") or "").strip()
                if t:
                    yield t[:MAX_CHARS]
    if os.environ.get("BP_EXTRA", "0") == "1":
        p = os.path.join(CH, "oasst2_en_conversations.jsonl.gz")
        if os.path.exists(p):
            with gzip.open(p, "rt") as f:
                for line in f:
                    try:
                        d = json.loads(line)
                    except Exception:
                        continue
                    t = (d.get("chosen") or "").strip()
                    if t:
                        yield t[:MAX_CHARS]


def main():
    convs = list(conversations())
    print("conversations: %d" % len(convs))
    rng = np.random.default_rng(0)
    order = rng.permutation(len(convs))
    n_val = max(1, int(len(convs) * VAL_FRAC))
    val_idx = set(order[:n_val].tolist())

    train_text = "\n".join(c for i, c in enumerate(convs) if i not in val_idx)
    raw = train_text.encode("utf-8")
    print("training bytes for the merges: %d (%.1f MB)" % (len(raw), len(raw) / 1e6))
    merges, vocab = train_bpe(raw, 256 + MERGES, log=lambda *a: None)
    print("learned merges: %d   vocabulary: %d symbols" % (len(merges), len(vocab)))
    ranks = build_ranks(merges)

    ids_all, bounds, split = [], [0], []
    n_unk = 0
    for i, c in enumerate(convs):
        b = c.encode("utf-8")
        ids = encode(b, merges, ranks)
        ids = [int(x) for x in ids]
        ids_all.extend(ids)
        bounds.append(len(ids_all))
        split.append(1 if i in val_idx else 0)

    ids_arr = np.asarray(ids_all, dtype=np.int32)
    os.makedirs(OUT, exist_ok=True)
    np.save(os.path.join(OUT, "ids_v12000.npy"), ids_arr)
    np.save(os.path.join(OUT, "bounds_v12000.npy"), np.asarray(bounds, dtype=np.int64))
    np.save(os.path.join(OUT, "split_v12000.npy"), np.asarray(split, dtype=np.int8))
    # vocabulary as text, so the trainer can print real words when it decodes a sample
    syms = []
    for i in range(len(vocab)):
        try:
            syms.append(decode([i], vocab).decode("utf-8", "replace"))
        except Exception:
            syms.append("?")
    json.dump(syms, open(os.path.join(OUT, "vocab_v12000.json"), "w"))
    json.dump({"name": "bpe_%d" % MERGES, "vocab_cap": len(vocab), "conversations": len(convs),
               "unk_tokens": n_unk, "tokens": int(len(ids_arr))},
              open(os.path.join(OUT, "meta_v12000.json"), "w"))

    print("tokens       : %d" % len(ids_arr))
    print("<unk> tokens : %d  (a byte-level BPE has no unknown token)" % n_unk)
    print("conversations: %d train / %d val" % (len(convs) - n_val, n_val))
    # ROUND TRIP PROOF on held-out text: the tokeniser must reproduce the text exactly
    for label, idx in (("train", 3), ("val", sorted(val_idx)[0])):
        text = convs[idx]
        back = decode([int(x) for x in encode(text.encode("utf-8"), merges, ranks)], vocab).decode("utf-8", "replace")
        print("round trip %-5s exact: %s" % (label, back == text))
        if back != text:
            print("   EXPECTED: %r" % text[:80])
            print("   GOT     : %r" % back[:80])
    print("written to %s" % OUT)


if __name__ == "__main__":
    main()
