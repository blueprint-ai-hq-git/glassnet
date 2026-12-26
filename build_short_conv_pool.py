#!/usr/bin/env python3
"""build_short_conv_pool.py - 2026-12-26: SHORT pool dominated by ordinary conversation.

Why: the first SHORT pool (data/pool_short/chat_short.jsonl, build_short_pool.py) was
61.3% bare numeric answers (17,473 of 28,497) and only 62 conversational rows, and the
SFT arm trained on it collapsed to one-token answers (docs/history/SHORT-SFT-COLLAPSE.md).
This pool keeps the answer length SHORT (<= MAX_ANS_TOK, always ends <eos>) but takes the
rows from real human/assistant dialogue (HH-RLHF helpful, OASST1 assistant replies,
OASST2 en conversations) so the answer is an actual sentence, not a number.
A small numeric slice (csqa/gsm8k-short/synth-math/facts/smalltalk) is kept so the pool
carries some one-token answers, capped at <= ~15% of rows instead of 61%.

Row format is the trained chat pool's: '<user> Q\\n<assistant> A<eos>'.
"""
import gzip
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bpe import BPETokenizer

OUT = "data/pool_short_conv/chat_short_conv.jsonl"
MAX_ANS_TOK = 64
MAX_CONV = 20000
MAX_NUM = 3000


def parse_hh(t):
    m = re.findall(r"(?:Human|human): (.*?)\n\n(?:Assistant|assistant): (.*?)(?=\n\n(?:Human|human):|\Z)",
                   t, flags=re.S)
    return [(q.strip(), a.strip()) for q, a in m]


def main():
    tok = BPETokenizer.load("data/chat/tokenizer.json")
    rows, seen = [], set()

    def add(src, lic, q, a, min_tok=3):
        q, a = q.strip(), a.strip()
        if not q or not a or len(q) > 500 or "\n" in a[:1]:
            return False
        key = (q, a)
        if key in seen:
            return False
        if a.isdigit() or re.fullmatch(r"-?\d+(\.\d+)?", a):
            return False   # numeric goes through the capped numeric slice only
        ans_ids = tok.encode(a, add_bos=False)
        if len(ans_ids) > MAX_ANS_TOK or len(ans_ids) < min_tok:
            return False
        seen.add(key)
        text = "<user> %s\n<assistant> %s<eos>" % (q, a)
        ids = tok.encode(text, add_bos=False)
        rows.append({"src": src, "lic": lic, "text": text, "ntok": len(ids),
                     "kind": "generalize", "ans_ntok": len(ans_ids)})
        return True

    n_conv = 0
    # 1) HH-RLHF helpful (Anthropic, MIT-licensed release on HF) - last human/assistant turn
    p = "data/chat/hh_rlhf_helpful_train.jsonl.gz"
    if os.path.exists(p):
        for line in gzip.open(p, "rt"):
            o = json.loads(line)
            pairs = parse_hh(o.get("chosen", ""))
            if pairs and n_conv < MAX_CONV:
                q, a = pairs[-1]
                if add("hh-rlhf", "MIT (HH-RLHF helpful)", q, a):
                    n_conv += 1

    # 2) OASST2 en conversations
    p = "data/chat/oasst2_en_conversations.jsonl.gz"
    if os.path.exists(p):
        for line in gzip.open(p, "rt"):
            o = json.loads(line)
            pairs = parse_hh(o.get("chosen", ""))
            if pairs and n_conv < MAX_CONV:
                q, a = pairs[-1]
                if add("oasst2", "Apache-2.0 (OASST2)", q, a):
                    n_conv += 1

    # 3) OASST1 trees: prompter/assistant pairs from ready trees
    p = "data/chat/oasst1_trees.jsonl.gz"
    if os.path.exists(p):
        for line in gzip.open(p, "rt"):
            if n_conv >= MAX_CONV:
                break
            o = json.loads(line)
            if o.get("tree_state") != "ready_for_export":
                continue
            stack = [(o["prompt"], None)]
            while stack and n_conv < MAX_CONV:
                msg, par = stack.pop()
                if par is not None and msg.get("role") == "assistant" and par.get("role") == "prompter":
                    if add("oasst1", "Apache-2.0 (OASST1)", par.get("text", ""), msg.get("text", "")):
                        n_conv += 1
                for r in msg.get("replies", []) or []:
                    stack.append((r, msg))

    # 4) small numeric slice, same sources as build_short_pool.py, capped
    n_num = 0
    p = "data/csqa/examples.json"
    if os.path.exists(p):
        for r in json.load(open(p, encoding="utf-8")):
            if n_num >= MAX_NUM:
                break
            a = r["a"].strip()
            if a.isdigit() or re.fullmatch(r"-?\d+(\.\d+)?", a):
                continue
            if add("csqa", "MIT (CommonsenseQA)", r["q"], a):
                n_num += 1
    p = "data/gsm8k/train-00000-of-00001.parquet"
    if os.path.exists(p) and n_num < MAX_NUM * 2:
        import pyarrow.parquet as pq
        for r in pq.read_table(p).to_pylist():
            if n_num >= MAX_NUM * 2:
                break
            a = r["answer"].split("####")[-1].strip()
            q = r["question"]
            if add("gsm8k-short", "MIT (GSM8K)", q, a):
                n_num += 1

    # 5) hand-written facts + smalltalk from build_short_pool.py
    import build_short_pool as bsp
    # 2026-12-26 fix: min_tok=1 for these hand-written one-word facts ("Paris" is 2 BPE tokens and the
    # old min_tok=3 filter silently dropped them - France, Italy, ... were missing from the pool)
    for q, a in bsp.FACTS.items():
        if add("facts", "MIT (own hand-written)", q, a, min_tok=1):
            n_num += 1
    for q, a in bsp.SMALLTALK.items():
        if add("smalltalk", "MIT (own hand-written)", q, a, min_tok=1):
            n_num += 1

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    from collections import Counter
    c = Counter(r["src"] for r in rows)
    ans = np.array([r["ans_ntok"] for r in rows])
    ntok = np.array([r["ntok"] for r in rows])
    num = sum(1 for r in rows if re.fullmatch(r"[A-Ea-e]\.?", r["text"].split("<assistant> ")[-1].replace("<eos>", "").strip())
              or re.fullmatch(r"-?\d+(\.\d+)?", r["text"].split("<assistant> ")[-1].replace("<eos>", "").strip()))
    print("rows=%d  per src: %s" % (len(rows), dict(c)))
    print("conversational rows=%d  numeric-ish rows=%d (%.1f%%)" % (len(rows) - num, num, 100.0 * num / max(1, len(rows))))
    print("answer tokens: median %.1f p90 %.1f max %d" % (np.median(ans), np.percentile(ans, 90), ans.max()))
    print("row tokens: median %.1f p90 %.1f max %d" % (np.median(ntok), np.percentile(ntok, 90), ntok.max()))
    json.dump({"rows": len(rows), "per_src": dict(c), "numeric_ish": num,
               "max_ans_tok": MAX_ANS_TOK, "ans_tok_median": float(np.median(ans)),
               "ans_tok_p90": float(np.percentile(ans, 90))},
              open(os.path.join(os.path.dirname(OUT), "meta.json"), "w"), indent=1)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
