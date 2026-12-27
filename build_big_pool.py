#!/usr/bin/env python3
"""build_big_pool.py - 2026-12-27: a MUCH BIGGER licensed SFT pool (data/poolBIG).

Why: the 100M chat model has only ever seen ~10M tokens (pool10M). A 100M model
wants ~2B tokens (Chinchilla). Every answer-quality problem we keep hitting
("2 + 2" -> "It is 24.") is the model having seen too little text.
This reads ONLY local, licence-recorded data (DATA_LICENSES.md):
  chat : SlimOrca (MIT) | ultrachat (MIT) | OpenOrca (MIT) | oasst2 (Apache-2.0)
         | hh_rlhf (MIT) | own facts/smalltalk (MIT)
  math : orca-math (MIT) | metamathqa (MIT) | openr1_math (Apache-2.0)
         | OpenMathInstruct-2 (CC-BY-4.0)
  code : magicoder (MIT) | apps (MIT) | OpenCodeInstruct (CC-BY-4.0, verified today)
  book : cosmopedia (Apache-2.0) | gutenberg (MIT/public domain)

Row format = same as pool10M: {"src","lic","text","ntok","kind"}.
Chat rows: "<user> ...\n<assistant> ...<eos>" (assistant turns end with <eos>).
Other tracks: text + "<eos>".

Usage: python build_big_pool.py [tokens_per_chat_src=...]
Writes data/poolBIG/pool.jsonl + meta.json. Safe to re-run (overwrites).
"""
import glob
import gzip
import json
import os
import re
import sys
import time

import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bpe import BPETokenizer

OUT_DIR = "data/poolBIG"
OUT = os.path.join(OUT_DIR, "pool.jsonl")
TOK = BPETokenizer.load("data/chat/tokenizer.json")

# per-source token caps (millions) - balanced so chat leads
CAPS = {
    # chat / instruction
    "slimorca": 25, "ultrachat": 25, "openorca": 15, "oasst2": 8, "hh-rlhf": 5,
    # math
    "orca-math": 12, "metamathqa": 10, "openr1-math": 3, "openmathinstruct": 8,
    # code
    "magicoder": 10, "apps": 8, "opencodeinstruct": 12,
    # book / knowledge
    "cosmopedia": 15, "gutenberg": 10,
}
LIC = {
    "slimorca": "MIT", "ultrachat": "MIT", "openorca": "MIT",
    "oasst2": "Apache-2.0", "hh-rlhf": "MIT", "orca-math": "MIT",
    "metamathqa": "MIT", "openr1-math": "Apache-2.0",
    "openmathinstruct": "CC-BY-4.0", "magicoder": "MIT", "apps": "MIT",
    "opencodeinstruct": "CC-BY-4.0", "cosmopedia": "Apache-2.0",
    "gutenberg": "MIT/PD",
}
counts, toks = {}, {}


def emit(src, text, w):
    cap = CAPS[src] * 1_000_000
    if toks.get(src, 0) >= cap:
        return False
    if not text or len(text) < 40:
        return False
    if len(text) > 24000:
        text = text[:24000]
    n = len(TOK.encode(text, add_bos=False))
    if n < 15:
        return False
    w.write(json.dumps({"src": src, "lic": LIC[src], "text": text,
                        "ntok": n, "kind": "generalize"}) + "\n")
    counts[src] = counts.get(src, 0) + 1
    toks[src] = toks.get(src, 0) + n
    return True


def chat_text(pairs):
    """pairs = [(role, text)] role in user/assistant -> pool chat format."""
    out = []
    for role, t in pairs:
        t = (t or "").strip()
        if not t:
            continue
        if role == "user":
            out.append("<user> " + t)
        elif role == "assistant":
            out.append("<assistant> " + t + "<eos>")
    return "\n".join(out)


def conv_from_labels(s):
    """hh_rlhf / oasst2 style 'Human: .. Assistant: ..' free text -> pairs."""
    parts = re.split(r"\n\n(?=Human:|Assistant:|human:|assistant:)", s)
    pairs = []
    for p in parts:
        m = re.match(r"(?i)(human|assistant):\s*(.*)", p, flags=re.S)
        if m:
            role = "user" if m.group(1).lower() == "human" else "assistant"
            pairs.append((role, m.group(2)))
    return pairs


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    t0 = time.time()
    w = open(OUT, "w", encoding="utf-8")

    # ---- chat: SlimOrca (MIT) ----
    p = "data/external/Open-Orca__SlimOrca/oo-labeled_correct.gpt4.sharegpt.jsonl"
    with open(p, encoding="utf-8", errors="ignore") as f:
        for line in f:
            if toks.get("slimorca", 0) >= CAPS["slimorca"] * 1_000_000:
                break
            try:
                o = json.loads(line)
            except Exception:
                continue
            pairs = []
            for m in o.get("conversations") or []:
                fr = (m.get("from") or "").lower()
                if fr == "human":
                    pairs.append(("user", m.get("value")))
                elif fr == "gpt":
                    pairs.append(("assistant", m.get("value")))
            emit("slimorca", chat_text(pairs), w)
    print("[poolBIG] slimorca %d rows %.1fM tok (%.0fs)"
          % (counts.get("slimorca", 0), toks.get("slimorca", 0) / 1e6, time.time() - t0),
          flush=True)

    # ---- chat: ultrachat (MIT) ----
    for f in sorted(glob.glob("data/external/ultrachat/data/*.parquet")):
        if toks.get("ultrachat", 0) >= CAPS["ultrachat"] * 1_000_000:
            break
        pf = pq.ParquetFile(f)
        for b in pf.iter_batches(batch_size=512, columns=["messages"]):
            for row in b.to_pylist():
                pairs = [(m.get("role"), m.get("content"))
                         for m in (row.get("messages") or [])
                         if m.get("role") in ("user", "assistant")]
                emit("ultrachat", chat_text(pairs), w)
                if toks.get("ultrachat", 0) >= CAPS["ultrachat"] * 1_000_000:
                    break
    print("[poolBIG] ultrachat %d rows %.1fM tok (%.0fs)"
          % (counts.get("ultrachat", 0), toks.get("ultrachat", 0) / 1e6, time.time() - t0),
          flush=True)

    # ---- chat: OpenOrca (MIT) ----
    for f in sorted(glob.glob("data/external/Open-Orca__OpenOrca/*.parquet")):
        if toks.get("openorca", 0) >= CAPS["openorca"] * 1_000_000:
            break
        pf = pq.ParquetFile(f)
        for b in pf.iter_batches(batch_size=512, columns=["question", "response"]):
            for row in b.to_pylist():
                pairs = [("user", row.get("question")), ("assistant", row.get("response"))]
                emit("openorca", chat_text(pairs), w)
                if toks.get("openorca", 0) >= CAPS["openorca"] * 1_000_000:
                    break
    print("[poolBIG] openorca %d rows %.1fM tok (%.0fs)"
          % (counts.get("openorca", 0), toks.get("openorca", 0) / 1e6, time.time() - t0),
          flush=True)

    # ---- chat: oasst2 (Apache-2.0) from the prepared conversations file ----
    p = "data/chat/oasst2_en_conversations.jsonl.gz"
    with gzip.open(p, "rt", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if toks.get("oasst2", 0) >= CAPS["oasst2"] * 1_000_000:
                break
            try:
                o = json.loads(line)
            except Exception:
                continue
            pairs = conv_from_labels(o.get("chosen") or "")
            if any(r == "assistant" for r, _ in pairs):
                emit("oasst2", chat_text(pairs), w)
    print("[poolBIG] oasst2 %d rows %.1fM tok (%.0fs)"
          % (counts.get("oasst2", 0), toks.get("oasst2", 0) / 1e6, time.time() - t0),
          flush=True)

    # ---- chat: hh_rlhf (MIT) ----
    for f in ("data/chat/hh_rlhf_helpful_train.jsonl.gz",):
        with gzip.open(f, "rt", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                if toks.get("hh-rlhf", 0) >= CAPS["hh-rlhf"] * 1_000_000:
                    break
                try:
                    o = json.loads(line)
                except Exception:
                    continue
                pairs = conv_from_labels(o.get("chosen") or "")
                if any(r == "assistant" for r, _ in pairs):
                    emit("hh-rlhf", chat_text(pairs), w)
    print("[poolBIG] hh-rlhf %d rows %.1fM tok (%.0fs)"
          % (counts.get("hh-rlhf", 0), toks.get("hh-rlhf", 0) / 1e6, time.time() - t0),
          flush=True)

    # ---- math: orca-math (MIT) ----
    f = "data/external/microsoft__orca-math-word-problems-200k/data/train-00000-of-00001.parquet"
    pf = pq.ParquetFile(f)
    for b in pf.iter_batches(batch_size=512, columns=["question", "answer"]):
        for row in b.to_pylist():
            emit("orca-math", chat_text([("user", row.get("question")),
                                         ("assistant", row.get("answer"))]), w)
        if toks.get("orca-math", 0) >= CAPS["orca-math"] * 1_000_000:
            break
    print("[poolBIG] orca-math %d rows %.1fM tok (%.0fs)"
          % (counts.get("orca-math", 0), toks.get("orca-math", 0) / 1e6, time.time() - t0),
          flush=True)

    # ---- math: metamathqa (MIT) ----
    d = json.load(open("data/knowledge/metamathqa_395k.json"))
    for o in d:
        if toks.get("metamathqa", 0) >= CAPS["metamathqa"] * 1_000_000:
            break
        emit("metamathqa", chat_text([("user", o.get("query")),
                                      ("assistant", o.get("response"))]), w)
    print("[poolBIG] metamathqa %d rows %.1fM tok (%.0fs)"
          % (counts.get("metamathqa", 0), toks.get("metamathqa", 0) / 1e6, time.time() - t0),
          flush=True)

    # ---- math: OpenR1-Math shard (Apache-2.0) ----
    pf = pq.ParquetFile("data/knowledge/openr1_math_shard0.parquet")
    for b in pf.iter_batches(batch_size=256, columns=["problem", "solution"]):
        for row in b.to_pylist():
            emit("openr1-math", chat_text([("user", row.get("problem")),
                                           ("assistant", row.get("solution"))]), w)
        if toks.get("openr1-math", 0) >= CAPS["openr1-math"] * 1_000_000:
            break
    print("[poolBIG] openr1-math %d rows %.1fM tok (%.0fs)"
          % (counts.get("openr1-math", 0), toks.get("openr1-math", 0) / 1e6, time.time() - t0),
          flush=True)

    # ---- math: OpenMathInstruct-2 (CC-BY-4.0) ----
    for f in sorted(glob.glob("data/external/nvidia__OpenMathInstruct-2/data/*.parquet")):
        if toks.get("openmathinstruct", 0) >= CAPS["openmathinstruct"] * 1_000_000:
            break
        pf = pq.ParquetFile(f)
        for b in pf.iter_batches(batch_size=128, columns=["problem", "generated_solution"]):
            for row in b.to_pylist():
                emit("openmathinstruct", chat_text([("user", row.get("problem")),
                                                    ("assistant", row.get("generated_solution"))]), w)
                if toks.get("openmathinstruct", 0) >= CAPS["openmathinstruct"] * 1_000_000:
                    break
    print("[poolBIG] openmathinstruct %d rows %.1fM tok (%.0fs)"
          % (counts.get("openmathinstruct", 0), toks.get("openmathinstruct", 0) / 1e6,
             time.time() - t0), flush=True)

    # ---- code: magicoder (MIT) ----
    with open("data/knowledge/magicoder_75k.jsonl", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if toks.get("magicoder", 0) >= CAPS["magicoder"] * 1_000_000:
                break
            try:
                o = json.loads(line)
            except Exception:
                continue
            emit("magicoder", chat_text([("user", o.get("problem")),
                                         ("assistant", o.get("solution"))]), w)
    print("[poolBIG] magicoder %d rows %.1fM tok (%.0fs)"
          % (counts.get("magicoder", 0), toks.get("magicoder", 0) / 1e6, time.time() - t0),
          flush=True)

    # ---- code: apps (MIT) ----
    with open("data/code/apps_train.jsonl", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if toks.get("apps", 0) >= CAPS["apps"] * 1_000_000:
                break
            try:
                o = json.loads(line)
            except Exception:
                continue
            sols = o.get("solutions")
            if isinstance(sols, str):
                try:
                    sols = json.loads(sols)
                except Exception:
                    sols = [sols]
            if isinstance(sols, str):
                sols = [sols]
            if not sols:
                continue
            emit("apps", chat_text([("user", o.get("question")),
                                    ("assistant", sols[0])]), w)
    print("[poolBIG] apps %d rows %.1fM tok (%.0fs)"
          % (counts.get("apps", 0), toks.get("apps", 0) / 1e6, time.time() - t0),
          flush=True)

    # ---- code: OpenCodeInstruct (CC-BY-4.0, verified 2026-12-27) ----
    for f in sorted(glob.glob("data/knowledge/opencodeinstruct_*.parquet")):
        if toks.get("opencodeinstruct", 0) >= CAPS["opencodeinstruct"] * 1_000_000:
            break
        pf = pq.ParquetFile(f)
        for b in pf.iter_batches(batch_size=128, columns=["input", "output"]):
            for row in b.to_pylist():
                emit("opencodeinstruct", chat_text([("user", row.get("input")),
                                                    ("assistant", row.get("output"))]), w)
                if toks.get("opencodeinstruct", 0) >= CAPS["opencodeinstruct"] * 1_000_000:
                    break
    print("[poolBIG] opencodeinstruct %d rows %.1fM tok (%.0fs)"
          % (counts.get("opencodeinstruct", 0), toks.get("opencodeinstruct", 0) / 1e6,
             time.time() - t0), flush=True)

    # ---- book/knowledge: cosmopedia (Apache-2.0) ----
    for p in sorted(glob.glob("data/knowledge/cosmo_*.parquet")):
        if toks.get("cosmopedia", 0) >= CAPS["cosmopedia"] * 1_000_000:
            break
        pf = pq.ParquetFile(p)
        for b in pf.iter_batches(batch_size=128, columns=["prompt", "text"]):
            for row in b.to_pylist():
                t = chat_text([("user", row.get("prompt")), ("assistant", row.get("text"))])
                if t:
                    emit("cosmopedia", t, w)
                if toks.get("cosmopedia", 0) >= CAPS["cosmopedia"] * 1_000_000:
                    break
    print("[poolBIG] cosmopedia %d rows %.1fM tok (%.0fs)"
          % (counts.get("cosmopedia", 0), toks.get("cosmopedia", 0) / 1e6, time.time() - t0),
          flush=True)

    # ---- book: gutenberg (MIT repo / public-domain text) ----
    for p in sorted(glob.glob("data/knowledge/gutenberg_shard*.parquet")):
        if toks.get("gutenberg", 0) >= CAPS["gutenberg"] * 1_000_000:
            break
        pf = pq.ParquetFile(p)
        for b in pf.iter_batches(batch_size=32, columns=["TEXT"]):
            for row in b.to_pylist():
                txt = (row.get("TEXT") or "") + "<eos>"
                emit("gutenberg", txt, w)
                if toks.get("gutenberg", 0) >= CAPS["gutenberg"] * 1_000_000:
                    break
    print("[poolBIG] gutenberg %d rows %.1fM tok (%.0fs)"
          % (counts.get("gutenberg", 0), toks.get("gutenberg", 0) / 1e6, time.time() - t0),
          flush=True)

    w.close()
    total = sum(toks.values())
    meta = {"counts": counts, "tokens": toks, "total_tokens": total,
            "licences": LIC, "caps_millions": CAPS,
            "built": time.strftime("%Y-%m-%d %H:%M"),
            "note": "2026-12-27 big pool from local licensed data only"}
    json.dump(meta, open(os.path.join(OUT_DIR, "meta.json"), "w"), indent=1)
    print("[poolBIG] DONE rows=%d tokens=%.1fM" % (sum(counts.values()), total / 1e6))


if __name__ == "__main__":
    main()
