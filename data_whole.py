"""data_whole.py - the WHOLE-EXAMPLE data pipeline (zero truncation).
- chat: every smoltalk conversation kept whole at natural length (rebuilt from the cached ids).
- csqa: tau/commonsense_qa (license MIT, verified via the HF card API - see DATA_LICENSES.md),
  one question = one whole example.
- books: PD whole chapters/sections (data_books.py).
- recall + math: generated FRESH each batch by math_gen (never stored, never truncated).
Sampler groups examples by natural length; very long ones run batch_size=1 with gradient
accumulation (streamed chunk-by-chunk through the growing latent bank). No max_seq_len
slicing exists anywhere in this pipeline - long examples simply stream longer.
"""
import os
import json
import re
import urllib.request
import numpy as np

PROJ = os.path.dirname(os.path.abspath(__file__))
CHAT = os.path.join(PROJ, "data", "chat")
BOOKS = os.path.join(PROJ, "data", "books")
CSQA_DIR = os.path.join(PROJ, "data", "csqa")
CSQA_URL = "https://huggingface.co/datasets/tau/commonsense_qa/resolve/main/data/"

import data_books as db
from bpe import BPETokenizer

_ASSIST, _USER, EOS = 4, 3, 2


def assert_csqa_license():
    """Hard license assertion, cached to disk with the verification payload for provenance."""
    prov = os.path.join(CSQA_DIR, "LICENSE-VERIFICATION.json")
    if os.path.exists(prov):
        p = json.load(open(prov))
        assert p["permissive"], "cached license check says NOT permissive: %s" % p
        return
    payload = None
    ok = False
    try:
        card = json.load(urllib.request.urlopen(
            "https://huggingface.co/api/datasets/tau/commonsense_qa", timeout=15))
        payload = {"api": card.get("cardData", {})}
        tags = card.get("cardData", {}).get("license_tags", [])
        ok = any("mit" in t for t in tags)
    except Exception:
        pass
    if not ok:                                   # fall back to the dataset README license block
        try:
            readme = urllib.request.urlopen(
                "https://huggingface.co/datasets/tau/commonsense_qa/raw/main/README.md",
                timeout=15).read().decode()
            m = re.search(r"license:\s*([^\n]+)", readme, re.I)
            payload = {"readme_license": m.group(1) if m else None}
            ok = bool(m) and "mit" in m.group(1).lower()
        except Exception:
            pass
    assert payload is not None, "could not fetch any license info for commonsense_qa"
    json.dump({"permissive": ok, "payload": payload}, open(prov, "w"))
    assert ok, "license assertion FAILED for commonsense_qa: %s" % payload


def fetch_csqa():
    """Download train+validation parquet, format each item as a whole chat example."""
    os.makedirs(CSQA_DIR, exist_ok=True)
    out = os.path.join(CSQA_DIR, "examples.json")
    if os.path.exists(out):
        return json.load(open(out))
    assert_csqa_license()
    items = []
    for split in ("train", "validation"):
        fn = "train-00000-of-00001.parquet" if split == "train" else "validation-00000-of-00001.parquet"
        p = os.path.join(CSQA_DIR, fn)
        if not os.path.exists(p):
            urllib.request.urlretrieve(CSQA_URL + fn, p)
        import pyarrow.parquet as pq
        tbl = pq.read_table(p).to_pylist()
        for row in tbl:
            ch = row["choices"]                      # {label: [...], text: [...]}
            lines = "\n".join("%s. %s" % (l, t) for l, t in zip(ch["label"], ch["text"]))
            key = row["answerKey"]
            letter = key
            text = ch["text"][ch["label"].index(key)] if key in ch["label"] else ""
            q = "%s\n%s" % (row["question"], lines)
            a = "%s. %s" % (letter, text)
            items.append({"q": q, "a": a, "src": "commonsense_qa"})
    json.dump(items, open(out, "w"))
    return items


def load_whole_corpus(tok):
    """Returns a list of whole examples: {ids, flags, kind}. NEVER truncated anywhere."""
    out = []
    # ---- chat: whole conversations from the cached token stream ----
    ids = np.load(os.path.join(CHAT, "train_ids.npy"))
    flags = np.load(os.path.join(CHAT, "train_flags.npy"))
    ends = np.where(ids == EOS)[0] + 1
    start = 0
    for e in ends:
        if e - start > 24:
            out.append({"ids": ids[start:e].tolist(), "flags": flags[start:e].astype(float).tolist(),
                        "kind": "chat"})
        start = int(e)
    # ---- csqa ----
    cache = {}
    for it in fetch_csqa():
        key = it["q"][:16]
        if key not in cache:
            cache[key] = (tok.encode("<user> " + it["q"], add_bos=False),
                          tok.encode("<assistant> " + it["a"], add_bos=False))
        w, a = cache[key]
        out.append({"ids": w + a + [EOS], "flags": [0.0] * len(w) + [1.0] * len(a) + [0.0], "kind": "csqa"})
    # ---- books: whole chapters/sections ----
    for gid, title, author, year in db.PD_TABLE:
        txt = open(os.path.join(BOOKS, "book_%d.txt" % gid), encoding="utf-8").read()
        for ch in db.chapter_split(txt):
            w = tok.encode(ch, add_bos=False) + [EOS]
            out.append({"ids": w, "flags": [1.0] * len(w), "kind": "book"})
    lens = [len(x["ids"]) for x in out]
    print("whole corpus: %d examples | chat %d csqa %d book %d | len p50 %d p90 %d max %d"
          % (len(out), sum(x['kind']=='chat' for x in out), sum(x['kind']=='csqa' for x in out),
             sum(x['kind']=='book' for x in out), int(np.median(lens)), int(np.percentile(lens, 90)), max(lens)))
    return out


class WholeSampler:
    """Draws a batch of WHOLE examples of one kind. Long examples -> bs=1 (grad-accum
    handled by the trainer's per-chunk optimizer steps). Short -> grouped & padded."""

    def __init__(self, corpus, seed=0):
        self.corpus = corpus
        self.rng = np.random.default_rng(seed)
        self.by_kind = {}
        for k in ("chat", "csqa", "book"):
            self.by_kind[k] = [x for x in corpus if x["kind"] == k]

    def draw(self, kind, max_tokens=4096):
        """Whole examples whose total length fits max_tokens (bs>=1, no truncation)."""
        pool = self.by_kind[kind]
        out = []
        tot = 0
        for _ in range(64):
            ex = pool[self.rng.integers(0, len(pool))]
            if tot + len(ex["ids"]) > max_tokens and out:
                break
            out.append(ex)
            tot += len(ex["ids"])
            if tot > max_tokens * 0.9:
                break
        return out

    def stats(self):
        return {k: len(v) for k, v in self.by_kind.items()}


if __name__ == "__main__":
    tok = BPETokenizer.load(os.path.join(CHAT, "tokenizer.json"))
    c = load_whole_corpus(tok)
    s = WholeSampler(c)
    print("stats:", s.stats())
