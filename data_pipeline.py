#!/usr/bin/env python3
"""data_pipeline.py - build the NEW 10M-token verified dataset pool (user order 2026-12-19).
Sources (license verified from official HF pages today):
  smoltalk Apache-native subsets (Apache 2.0) | oasst2 (Apache 2.0)
  openwebtext subset (CC0 packaging) | orca-math-200k (MIT) | gsm8k train (MIT, local)
Output: data/pool10M/ - jsonl with {src, lic, text} - targets ~10M tokens, English only.
Disk law: streaming downloads, no full-corpus caching (~3-4 GB max)."""
import gzip
import json
import os
import re
import sys
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bpe import BPETokenizer

OUT = os.environ.get("POOL_DIR", "data/pool10M")
os.makedirs(OUT, exist_ok=True)
TARGET_TOKENS = int(os.environ.get("POOL_TOKENS", "10000000"))
SLACK = max(1.0, TARGET_TOKENS / 1e7)          # 1.0 for the 10M pool, 20.0 for 200M

tok = BPETokenizer.load("data/chat/tokenizer.json")
W = open(os.path.join(OUT, "pool.jsonl"), "w", encoding="utf-8")
counts = {}
kind_tok = {"generalize": 0, "memorize": 0}
total_tok = 0


def keep(text):
    if not text or len(text) < 40:
        return False
    if len(text) > 20000:                       # skip monsters, keep streaming light
        text = text[:20000]
    letters = sum(1 for c in text if c.isalpha())
    return letters / max(1, len(text)) > 0.55   # crude English filter


def emit(src, lic, text):
    global total_tok
    if not keep(text):
        return False
    n = len(tok.encode(text, add_bos=False))
    if n < 20:
        return False
    # SORTING (2026-12-23): memorize = canonical-answer rows (math with one exact
    # answer), generalize = prose / dialogue / instructions. MoE experts are meant to
    # be separated by this; the 10M pool gets the same tag so runs stay comparable.
    kind = "memorize" if src in ("orca-math", "gsm8k") else "generalize"
    W.write(json.dumps({"src": src, "lic": lic, "text": text, "ntok": n, "kind": kind}) + "\n")
    counts[src] = counts.get(src, 0) + 1
    kind_tok[kind] = kind_tok.get(kind, 0) + n
    total_tok += n
    return True


def hf_jsonl(url, src, lic, limit=None):
    """stream a gzipped jsonl straight from HF and emit rows"""
    print("[pool] streaming %s" % url, flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "glassnet/0.1"})
    with gzip.open(urllib.request.urlopen(req, timeout=60), "rt", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if limit and counts.get(src, 0) >= limit:
                break
            try:
                o = json.loads(line)
            except Exception:
                continue
            yield o


def run():
    # 1) smoltalk Apache-native subsets (chat/instruct core)
    #    magpie-ultra via datasets streaming (parquet shards)
    from datasets import load_dataset
    ds = load_dataset("HuggingFaceTB/smoltalk", "smol-magpie-ultra", split="train",
                      streaming=True)
    n0 = counts.get("smol-magpie-ultra", 0)
    for o in ds:
        msgs = o.get("messages") or []
        # FIX 2026-12-22: <eos> after EVERY assistant turn. Without it the model
        # never learns to stop (0/13,596 pool rows had id 2) and multi-turn rows
        # teach "answer -> next question" (topic drift).
        text = "\n".join(
            ("<assistant> " + m["content"] + "<eos>") if m["role"] == "assistant"
            else "<user> " + m["content"] for m in msgs)
        if emit("smol-magpie-ultra", "Apache-2.0", text) and \
                total_tok > 0.35 * TARGET_TOKENS:
            break
        if counts.get("smol-magpie-ultra", 0) - n0 > 60000 * SLACK:
            break
    print("[pool] magpie done: %s rows | total %d tok" % (counts, total_tok), flush=True)

    # 2) oasst2 human chat trees (quality label > 0.3 filter)
    ds = load_dataset("OpenAssistant/oasst2", split="train", streaming=True)
    parent, conv = {}, {}
    for o in ds:
        if o.get("lang") != "en" or o.get("deleted"):
            continue
        qd = o.get("labels") or {}
        qv = (qd.get("quality") or {}).get("value")
        # BUG 2026-12-20: streamed oasst2 rows often have labels=None -> qv None was
        # treated as 0 < 0.3 -> EVERY assistant message skipped -> 3,316 prompt-only
        # rows (62.6% of chat rows, zero training signal). Only filter when a score exists.
        if o.get("role") == "assistant" and qv is not None and qv < 0.3:
            continue
        parent[o["message_id"]] = o
        conv.setdefault(o.get("message_tree_id"), []).append(o)
        if len(conv) > 40000 * SLACK:
            break
    for tid, msgs in conv.items():
        by_parent = {}
        for m in msgs:
            by_parent.setdefault(m.get("parent_id"), []).append(m)
        # walk root->leaf best-quality chain
        roots = [m for m in msgs if not m.get("parent_id")]
        if not roots:
            continue
        cur, chain = roots[0], [roots[0]]
        while True:
            kids = by_parent.get(cur["message_id"], [])
            if not kids:
                break
            cur = max(kids, key=lambda m: ((m.get("labels") or {}).get("quality") or {}).get("value", 0))
            chain.append(cur)
        text = "\n".join(
            ("<assistant> " + m["text"] + "<eos>") if m["role"] == "assistant"
            else "<user> " + m["text"] for m in chain)
        if not any(m["role"] == "assistant" for m in chain):
            continue                       # never emit a prompt-only row (no signal)
        emit("oasst2", "Apache-2.0", text)
        if total_tok > 0.55 * TARGET_TOKENS:
            break
    print("[pool] oasst2 done: %s rows | total %d tok" % (counts, total_tok), flush=True)

    # 3) orca-math (MIT) - math word problems [kind=memorize] - before the filler so
    #    the math share is guaranteed; 4) openwebtext fills the rest to TARGET.
    n0 = counts.get("orca-math", 0)
    ds = load_dataset("microsoft/orca-math-word-problems-200k", split="train",
                      streaming=True)
    for o in ds:
        emit("orca-math", "MIT", "<user> " + o["question"] + "<assistant> " + o["answer"] + "<eos>")
        if counts.get("orca-math", 0) - n0 > 30000 * SLACK or total_tok > TARGET_TOKENS:
            break
    print("[pool] orca-math done: %s rows | total %d tok" % (counts, total_tok), flush=True)

    # 4) openwebtext subset (CC0 packaging) - language breadth [kind=generalize]
    ds = load_dataset("Skylion007/openwebtext", split="train", streaming=True)
    for o in ds:
        emit("openwebtext", "CC0-1.0(packaging)", o["text"] + "<eos>")
        if total_tok > TARGET_TOKENS:
            break
    print("[pool] openwebtext done: %s rows | total %d tok" % (counts, total_tok), flush=True)
    W.close()
    meta = {"counts": counts, "total_tokens": total_tok, "kind_tokens": kind_tok,
            "sources": {
                "smol-magpie-ultra": "Apache-2.0 (HF HuggingFaceTB/smoltalk, verified 2026-12-19)",
                "oasst2": "Apache-2.0 (HF OpenAssistant/oasst2, verified 2026-12-19)",
                "openwebtext": "CC0-1.0 packaging (HF Skylion007/openwebtext, verified 2026-12-19)",
                "orca-math": "MIT (HF microsoft/orca-math-word-problems-200k, verified 2026-12-19)"}}
    json.dump(meta, open(os.path.join(OUT, "meta.json"), "w"), indent=1)
    print("[pool] DONE: %d rows, %d tokens | %s" % (sum(counts.values()), total_tok, counts),
          flush=True)


if __name__ == "__main__":
    run()
